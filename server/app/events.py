"""Event outbox. Every state change (work accepted, credits moved, job reviewed,
round merged) becomes an event with a DETERMINISTIC id, so writing it twice is a
no-op. Events are stored in the 'events' collection and, when HIVE_KAFKA is set,
published to Kafka through Prosody (prosody-events), keyed by job or member so
per-key order is kept and Prosody's id-based dedup drops repeats downstream."""
import asyncio, os, threading, time
from hive_core.signing import sha256

TOPIC = os.environ.get("HIVE_TOPIC", "hive-events")


class Outbox:
    def __init__(self, store):
        self.s = store
        self.client = None
        self.loop = None
        self.pending = []
        self.lock = threading.Lock()

    def emit(self, type_: str, key: str, data: dict, dedup: str) -> bool:
        """Record an event once. Returns False if it was already recorded."""
        eid = "ev-" + sha256(f"{type_}:{dedup}".encode())[:32]
        with self.lock:
            if self.s.exists("events", eid):  # memory, or the backend for events older than the window
                return False
            ev = {"id": eid, "type": type_, "key": key, "t": int(time.time()), "data": data}
            self.s.put("events", eid, ev)
            self.pending.append(ev)
        return True

    async def start(self):
        """Connect to Kafka via Prosody if configured (Kafka 4.0+ required)."""
        servers = os.environ.get("HIVE_KAFKA")
        mock = os.environ.get("HIVE_KAFKA_MOCK") == "1"
        if not (servers or mock):
            return
        from prosody import ProsodyClient
        self.client = await ProsodyClient.create(bootstrap_servers=servers or "localhost:9092", group_id="hive-api",
                                                 source_system="hive-api", subscribed_topics=TOPIC, mock=mock,
                                                 probe_port=None)
        print(f"event bus: prosody -> {TOPIC} ({'mock' if mock else servers})")

    async def flush(self):
        if not self.client:
            self.pending.clear()
            return
        with self.lock:
            batch, self.pending = self.pending, []
        for ev in batch:
            try:
                await self.client.send(TOPIC, ev["key"], ev)  # payload "id" = Prosody dedup key
            except Exception as e:
                print("event publish failed, will retry:", type(e).__name__)
                with self.lock:
                    self.pending.insert(0, ev)
                break
