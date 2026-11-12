import asyncio
from pathlib import Path
import sys

from websockets.asyncio.client import connect

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.codec import decode_frame, encode_frame
from client_server.ws.protocol.messages import MessageType
from client_server.ws.protocol.schemas import Frame
from client_server.ws.session_model import SessionModel


def test_cogwam_evaluation_state_is_allocated_per_session():
    policy_dir = Path(__file__).resolve().parents[1] / "policy/HWM_CogWAM/CogWAM"
    sys.path.insert(0, str(policy_dir))
    try:
        from cogwam.eval.robodojo_policy import Model
    finally:
        sys.path.remove(str(policy_dir))

    base = Model.__new__(Model)
    base._initialize_evaluation_state()
    first = base.new_evaluation()
    second = base.new_evaluation()
    caches = (
        "obs_by_env", "vlm_source_by_env", "action_chunks_by_env",
        "normalized_action_chunks_by_env", "rtc_debug_replans_by_env",
        "planner_text_by_env", "semantic_memory_by_env",
        "cached_current_subtask_by_env", "step_by_env",
    )
    for cache in caches:
        getattr(first, cache)[0] = "first"
        assert not getattr(second, cache)
        assert not getattr(base, cache)
    first._latest_env_idx_list.append(2)
    second.reset()
    assert first._latest_env_idx_list == [0, 2]
    assert all(getattr(first, cache)[0] == "first" for cache in caches)


def test_interleaved_clients_reconnect_reset_and_close_independently():
    class Model:
        def __init__(self):
            self.reset()

        def new_evaluation(self):
            return Model()

        def prepare_case(self, metadata):
            self.seed = metadata["policy_seed"]

        def reset(self):
            self.seed = 0
            self.step = 0

        def sample(self):
            self.step += 1
            return [self.seed, self.step]

    async def request(ws, evaluation_id, request_id, message_type, **payload):
        await ws.send(encode_frame(Frame(
            evaluation_id=evaluation_id, request_id=request_id,
            message_type=message_type, payload=payload,
        )))
        return Frame.from_wire_dict(decode_frame(await ws.recv()))

    async def scenario():
        model = SessionModel(Model(), Model)
        server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
        await server.start()
        try:
            async with connect(server.url) as a, connect(server.url) as b:
                await request(a, "A", "seed", MessageType.PREPARE_CASE, policy_seed=101)
                await request(b, "B", "seed", MessageType.PREPARE_CASE, policy_seed=202)
                first, second = await asyncio.gather(
                    request(a, "A", "step1", MessageType.CALL, func_name="sample"),
                    request(b, "B", "step1", MessageType.CALL, func_name="sample"),
                )
                assert first.evaluation_id == "A"
                assert second.evaluation_id == "B"
                assert first.payload["result"] == [101, 1]
                assert second.payload["result"] == [202, 1]
                await request(b, "B", "reset", MessageType.RESET)
            # TCP loss preserves session identity and the exactly-once receipt.
            async with connect(server.url) as a:
                replay = await request(a, "A", "step1", MessageType.CALL, func_name="sample")
                assert replay == first
                fresh = await request(a, "A", "step2", MessageType.CALL, func_name="sample")
                assert fresh.payload["result"] == [101, 2]
                await a.send(encode_frame(Frame(
                    evaluation_id="A", request_id="close", message_type=MessageType.CLOSE,
                )))
                await a.wait_closed()
                assert "A" not in model._sessions
                assert model._sessions["B"].seed == model._sessions["B"].step == 0
        finally:
            await server.stop()

    asyncio.run(scenario())
