"""Curated hard seed prompt pairs (paraphrases and adversarial near-misses) for S16."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SeedPair:
    """Single manually authored evaluation pair."""

    prompt_a: str
    prompt_b: str
    label: str  # "paraphrase" | "near_miss"
    category: str


# At least 25 manually authored paraphrase pairs + 55 hard near-miss pairs (>= 50 hard cases).
HARD_PARAPHRASE_PAIRS: tuple[SeedPair, ...] = (
    SeedPair(
        "How do I reset my API key?",
        "What are the steps to regenerate or reset an API key?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "Explain why Redis cache hits fail when temperature is high.",
        "Why does the cache bypass requests with elevated temperature?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "What is the difference between a process and a thread?",
        "How do operating system threads differ from processes?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "How does TLS encryption protect HTTP traffic?",
        "In what ways does TLS secure data sent over HTTP?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "Summarize how a token bucket rate limiter works.",
        "Explain the token bucket algorithm used for rate limiting.",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "What causes a database deadlock?",
        "Why do deadlocks happen in relational databases?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "How can I reduce Docker image build size?",
        "What are effective ways to shrink a Docker container image?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "Why use connection pooling in PostgreSQL?",
        "What benefits does PostgreSQL connection pooling provide?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "Explain eventual consistency in distributed systems.",
        "What does eventual consistency mean for distributed databases?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "How do circuit breakers prevent cascading failures?",
        "Why are circuit breakers useful against cascading outages?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "What is cosine similarity between two vectors?",
        "How is cosine similarity defined for embedding vectors?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "How do I inspect running containers in Docker?",
        "Which command lists active Docker containers?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "What does an HTTP 429 status code mean?",
        "Why does an API return HTTP 429 Too Many Requests?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "How does asyncio avoid blocking the event loop?",
        "Explain non-blocking I/O concurrency in Python asyncio.",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "Why hash API keys with SHA-256 instead of storing plaintext?",
        "What security benefit comes from hashing API tokens before saving them?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "What is the role of an inverse index in full-text search?",
        "How do inverted indexes speed up text search engines?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "Explain Server-Sent Events for streaming APIs.",
        "How does SSE stream incremental chunks over HTTP?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "What is L2 normalization for vector embeddings?",
        "Why normalize embedding vectors to unit L2 length?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "How do you roll back a migration in Alembic?",
        "What command downgrades a schema version using Alembic?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "Why measure p95 and p99 latency instead of just the mean?",
        "What do tail latency percentiles reveal that averages hide?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "Explain the purpose of a Kubernetes readiness probe.",
        "What does a /readyz health check indicate to a load balancer?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "How does LRU cache eviction decide what to drop?",
        "Which entries are removed first under least-recently-used eviction?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "What are the main advantages of structured JSON logging?",
        "Why emit logs in JSON format instead of plain text?",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "How does HNSW speed up approximate nearest neighbor search?",
        "Explain hierarchical navigable small world graphs for vector search.",
        "paraphrase",
        "paraphrase_hard",
    ),
    SeedPair(
        "What happens when a reverse proxy times out upstream?",
        "Why does a gateway return 504 Gateway Timeout on slow backends?",
        "paraphrase",
        "paraphrase_hard",
    ),
)

_BASE_HARD_NEAR_MISS_PAIRS: tuple[SeedPair, ...] = (
    # Antonyms / opposing actions
    SeedPair("How do I open an account?", "How do I close an account?", "near_miss", "antonym"),
    SeedPair(
        "Enable two-factor authentication on my profile",
        "Disable two-factor authentication on my profile",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Start the PostgreSQL container",
        "Stop the PostgreSQL container",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Sort query results in ascending order",
        "Sort query results in descending order",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Grant read access to the S3 bucket",
        "Revoke read access from the S3 bucket",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Compress the backup tar archive",
        "Decompress the backup tar archive",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Mount an external volume in Linux",
        "Unmount an external volume in Linux",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Allow inbound traffic on port 443",
        "Block inbound traffic on port 443",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Increase the worker pool size",
        "Decrease the worker pool size",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Import environment variables from a file",
        "Export environment variables to a file",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Connect the replica to the primary node",
        "Disconnect the replica from the primary node",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Lock a table during database migration",
        "Unlock a table after database migration",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Encrypt user payloads before storing",
        "Decrypt user payloads before reading",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Add a new user to the admin group",
        "Remove a user from the admin group",
        "near_miss",
        "antonym",
    ),
    SeedPair(
        "Advantages of using microservices architecture",
        "Disadvantages of using microservices architecture",
        "near_miss",
        "antonym",
    ),
    # Negations
    SeedPair(
        "Which Python built-in types are mutable?",
        "Which Python built-in types are not mutable?",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "Does Redis persist cache data on restart?",
        "Does Redis lose cache data on restart?",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "Should API keys be stored in environment variables?",
        "Should API keys not be stored in source files?",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "Why does streaming cache hits work with SSE?",
        "Why does streaming cache hits fail without SSE?",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "When should caching be enabled for chat requests?",
        "When should caching not be enabled for chat requests?",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "Is SQLite safe for concurrent multi-writer workloads?",
        "Why is SQLite unsafe for concurrent multi-writer workloads?",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "Can stateless HTTP servers rely on in-memory sessions?",
        "Can stateless HTTP servers avoid in-memory sessions?",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "Are foreign keys always enforced by default in PostgreSQL?",
        "Are foreign keys never enforced when omitted in PostgreSQL?",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "List countries that participate in the Schengen area",
        "List European countries that do not participate in the Schengen area",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "Which HTTP methods are idempotent?",
        "Which HTTP methods are not idempotent?",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "Foods that contain gluten",
        "Foods that do not contain gluten",
        "near_miss",
        "negation",
    ),
    SeedPair(
        "Animals that can fly",
        "Birds that cannot fly",
        "near_miss",
        "negation",
    ),
    # Different numbers, versions, or quantities
    SeedPair(
        "Configure upstream timeout for 5 seconds",
        "Configure upstream timeout for 50 seconds",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Enforce a rate limit of 100 requests per minute",
        "Enforce a rate limit of 1000 requests per minute",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Upgrade Python 3.11 to Python 3.12",
        "Upgrade Python 3.12 to Python 3.13",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Compute 15 percent of 200",
        "Compute 15 percent of 2000",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Show the top 3 SQL optimization techniques",
        "Show the top 10 SQL optimization techniques",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Set Redis key TTL to 60 seconds",
        "Set Redis key TTL to 3600 seconds",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Explain HTTP status code 401 vs 403",
        "Explain HTTP status code 401 vs 404",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Compare TLS 1.2 and TLS 1.3 handshake latency",
        "Compare TLS 1.1 and TLS 1.2 handshake latency",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Allocate 2 vCPU and 4 GB RAM for gateway",
        "Allocate 4 vCPU and 16 GB RAM for gateway",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Calculate the compound interest over 5 years at 4%",
        "Calculate the compound interest over 10 years at 4%",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Explain World War I causes",
        "Explain World War II causes",
        "near_miss",
        "number",
    ),
    SeedPair(
        "Summarize the 14th Amendment of the US Constitution",
        "Summarize the 15th Amendment of the US Constitution",
        "near_miss",
        "number",
    ),
    # Different entities / proper nouns / languages
    SeedPair(
        "What is the capital of France?",
        "What is the capital of Germany?",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "Compare PostgreSQL and MySQL",
        "Compare PostgreSQL and MongoDB",
        "near_miss",
        "entity",
    ),
    SeedPair("Deploy a FastAPI app on AWS", "Deploy a FastAPI app on GCP", "near_miss", "entity"),
    SeedPair("Who wrote the play Hamlet?", "Who wrote the play Macbeth?", "near_miss", "entity"),
    SeedPair(
        "Tourist visa policy for Japan",
        "Tourist visa policy for Canada",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "Convert Celsius to Fahrenheit",
        "Convert Kelvin to Fahrenheit",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "Write binary search in Python",
        "Write binary search in Rust",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "Who invented the telephone?",
        "Who invented the telegraph?",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "Explain how photosynthesis works in plants",
        "Explain how cellular respiration works in animals",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "What is the boiling point of water?",
        "What is the boiling point of ethanol?",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "Summarize the Apollo 11 moon mission",
        "Summarize the Apollo 13 mission",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "Average annual rainfall in Seattle",
        "Average annual rainfall in Phoenix",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "Explain the syntax of map in JavaScript",
        "Explain the syntax of map in Go",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "What is the GDP of Brazil?",
        "What is the GDP of Argentina?",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "How does TCP differ from UDP?",
        "How does QUIC differ from UDP?",
        "near_miss",
        "entity",
    ),
    SeedPair(
        "Translate Hello to Spanish",
        "Translate Hello to French",
        "near_miss",
        "entity",
    ),
)

# 10 additional hand-written tricky near-misses outside the heuristic guard's design scope:
# implicit negation ('rarely', 'hardly', 'instead of'), lowercase units (10 mg vs 10 g, 10 ms
# vs 10 s), dates without digit/entity deltas, pronoun-dependent targets, and swapped subjects.
HARD_OUT_OF_SCOPE_TRICKY_PAIRS: tuple[SeedPair, ...] = (
    SeedPair(
        "Does the cache rarely evict pinned keys?",
        "Does the cache frequently evict pinned keys?",
        "near_miss",
        "implicit_negation",
    ),
    SeedPair(
        "This migration will hardly affect read latency",
        "This migration will severely affect read latency",
        "near_miss",
        "implicit_negation",
    ),
    SeedPair(
        "Run vacuum instead of restarting the database",
        "Run vacuum before restarting the database",
        "near_miss",
        "implicit_negation",
    ),
    SeedPair(
        "Administer a 10 mg dosage before meals",
        "Administer a 10 g dosage before meals",
        "near_miss",
        "unit",
    ),
    SeedPair(
        "Wait 10 ms before retrying failed requests",
        "Wait 10 s before retrying failed requests",
        "near_miss",
        "unit",
    ),
    SeedPair(
        "Publish the release notes on 03/04/2025",
        "Publish the release notes on 04/03/2025",
        "near_miss",
        "date",
    ),
    SeedPair(
        "Purge audit logs written before Monday",
        "Purge audit logs written after Monday",
        "near_miss",
        "date",
    ),
    SeedPair(
        "After upgrading the proxy, should I restart it?",
        "After upgrading the backend, should I restart it?",
        "near_miss",
        "pronoun",
    ),
    SeedPair(
        "What happens when a dog chases a cat?",
        "What happens when a cat chases a dog?",
        "near_miss",
        "swapped_subject",
    ),
    SeedPair(
        "Should managers review employees every quarter?",
        "Should employees review managers every quarter?",
        "near_miss",
        "swapped_subject",
    ),
)

HARD_NEAR_MISS_PAIRS: tuple[SeedPair, ...] = (
    _BASE_HARD_NEAR_MISS_PAIRS + HARD_OUT_OF_SCOPE_TRICKY_PAIRS
)

ALL_HARD_SEED_PAIRS: tuple[SeedPair, ...] = HARD_PARAPHRASE_PAIRS + HARD_NEAR_MISS_PAIRS
