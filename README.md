# Hermes New Employee Agent

This deployment runs a pinned Hermes release as a Feishu gateway and adds WeKnora-specific plugins and skills without maintaining a Hermes source fork.

## Image source

The base image is the official `nousresearch/hermes-agent` release image. Because direct Docker Hub access is unavailable in this environment, Compose pulls the same `v2026.7.1` content through the DaoCloud mirror and pins manifest digest `sha256:b6c019...6cc0f`.

## Configure

```bash
cp .env.example .env
```

Set the Feishu credentials, WeKnora Agent API key, Agent ID, model endpoint, and model ID in `config/config.yaml`.

Create a dedicated WeKnora Agent and set `WEKNORA_AGENT_ID`. Attach exactly the
two approved knowledge bases, `人力知识库` and `慧宝`, enable chat and rerank, retain
multi-turn context, and expose only read-only tools inside the Agent. Hermes
sessions are durably mapped to WeKnora sessions in
`WEKNORA_AGENT_STATE_DB`; requests are idempotent. The feedback storage schema
supports historical `agent`, `atomic`, `atomic_fallback`, and `legacy` answer modes, but the
pinned Feishu feedback hook does not yet call `record_answer`, so production
feedback does not record these modes until that adapter integration is added.

Leave `WEKNORA_AGENT_ROUTE_ENABLED=false` during setup. The 60-second total
budget is configured by `WEKNORA_AGENT_TIMEOUT_SECONDS`; one retry is currently
a fixed orchestration contract, not a configurable environment setting. The
Hermes plugin no longer calls WeKnora's direct retrieval APIs; enterprise
knowledge questions go through the configured WeKnoraAgent only.

Protect `.env` with owner-only permissions and inject production values from the deployment secret manager:

```bash
chmod 600 .env
```

Hermes currently reads these credentials from environment variables and does not consume Docker Compose secret files directly. Do not add live values to the image, Compose YAML, Git, logs, or test fixtures.

The Compose network defaults to this repository's `weknora_WeKnora-network`. Override `WEKNORA_NETWORK` when the existing WeKnora deployment uses a different Docker network.

## Validate and run

```bash
/usr/bin/python3 -m unittest discover -s tests -p 'test_*.py' -v
docker compose config --quiet
docker compose build hermes-gateway
docker compose up -d hermes-gateway hermes-cleanup
```

The gateway state is stored under `/opt/data`. Plugins and skills are seeded from the derived image during s6 initialization.

Feishu continues to show tool execution progress while a request is running. Assistant response text is buffered until citation finalization and validation complete, then displayed once as the final answer. This prevents an unvalidated intermediate answer from appearing before the cited result.

To manually clear completed/failed Agent request payload cache without deleting
Hermes-WeKnora session mappings:

```bash
/usr/bin/python3 scripts/clear_agent_cache.py --db "${WEKNORA_AGENT_STATE_DB:-/opt/data/feedback/feedback.db}"
```

Use `--dry-run` first when operating on production data. Mapping cleanup is
separate and requires the explicit `--include-mappings` flag.

## Validation levels

Run the offline contract, isolation, policy, cleanup, and simulated concurrency suite before every image build:

```bash
/usr/bin/python3 -m unittest discover -s tests -p 'test_*.py' -v
```

After setting the environment for a non-production WeKnora tenant, run the Agent route load check:

```bash
/usr/bin/python3 scripts/load_agent_route.py --users 20 --duration 120
```

The load script prints actual success rate and P50/P95 latency as JSON. It covers the direct Agent route. Feishu delivery, model quality, multi-turn behavior, feedback-card callbacks, and the 50-question acceptance target must still be measured in the staged pilot; do not treat an offline result as full end-to-end acceptance.

See [RUNBOOK.md](./RUNBOOK.md) for production deployment, rollback, backup, health checks, and pilot gates.

Agent authentication/permission/configuration errors fail closed. Retryable
Agent availability, rate-limit, timeout, or empty-result failures return a typed
Agent-route error; Hermes does not degrade to a direct WeKnora retrieval path.
