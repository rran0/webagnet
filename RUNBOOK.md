# Hermes New Employee Agent Runbook

## Preconditions

- Docker Engine and Docker Compose v2 are installed.
- WeKnora is reachable on the selected external Docker network.
- The Hermes image is pinned to an approved release and production manifest digest.
- A dedicated WeKnora tenant API key has access to the approved Agent.
- A dedicated model API credential and a non-production validation tenant exist.

## Feishu application

1. Create an internal enterprise application and enable the Bot capability.
2. Grant required scopes: `im:message`, `im:message:send_as_bot`, `im:resource`, `im:chat`, and `im:chat:readonly`.
3. Recommended identity scopes: `admin:app.info:readonly` and `contact:user.id:readonly`.
4. Subscribe to `im.message.receive_v1`. For native approval cards also subscribe to `card.action.trigger` and enable Interactive Card capability.
5. Select Long Connection (WebSocket). Do not configure a second webhook ingress for this deployment.
6. Publish the application version and complete enterprise administrator approval.
7. Keep `FEISHU_GROUP_POLICY=disabled`, `FEISHU_ALLOW_BOTS=none`, and use only direct messages.

Only one running Hermes instance may hold the same Feishu App ID WebSocket connection.

## WeKnora setup

1. Create a dedicated service identity; do not reuse an administrator or employee key.
2. Configure the dedicated WeKnoraAgent with exactly the approved knowledge bases: `人力知识库` and `慧宝`.
3. Set `WEKNORA_BASE_URL` to the internal service name, not a public endpoint.
4. Verify the Agent session create/delete and message create/stop APIs using the service key.
5. Confirm Agent answers return usable source metadata when enterprise knowledge is cited.
6. Create a dedicated Agent with exactly the two approved knowledge bases,
   `人力知识库` and `慧宝`,
   chat and rerank enabled, multi-turn context enabled, and read-only tools only.
   Record its ID in `WEKNORA_AGENT_ID`; never paste its key or any live secret
   into tickets, commands retained in shell history, logs, or Git.
7. Exercise the Agent session create/delete and message create/stop APIs, plus
   every enabled read-only tool, in the non-production tenant. Verify Hermes to
   WeKnora session mappings survive a gateway restart and remain isolated.

## First deployment

```bash
cp .env.example .env
chmod 600 .env
# Edit .env and config/config.yaml; never commit the values.
docker network inspect "${WEKNORA_NETWORK:-weknora_default}"
docker compose config --quiet
/usr/bin/python3 -m unittest discover -s tests -p 'test_*.py' -v
docker compose build --pull hermes-gateway hermes-cleanup
docker compose up -d hermes-gateway hermes-cleanup
docker compose ps
docker compose logs --tail=200 hermes-gateway
```

Start with `WEKNORA_AGENT_ROUTE_ENABLED=false`. Validate the dedicated Agent
directly, then enable the route for project members and restart only the
gateway. Confirm mapping, timeout, retry, and Agent-route error logs before
widening the pilot. The database schema is ready for `answer_mode`, but
do not use it as an operational signal until the Feishu feedback hook is wired
to `record_answer` and that integration is validated end to end.

Run the Agent route load check from a shell with the validation credentials exported:

```bash
/usr/bin/python3 scripts/load_agent_route.py --users 20 --duration 120
```

在启用 Agent 默认路由前，还必须从宿主机运行 Agent live 发布门禁。该测试使用随机会话验证同一 WeKnora Agent 的两轮上下文；测试结束会删除它创建的远端会话：

```bash
set -a
. ./.env
set +a
WEKNORA_BASE_URL=http://127.0.0.1:18080 \
RUN_HERMES_WEKNORA_LIVE_TESTS=1 \
LC_ALL=en_US.UTF-8 \
/usr/bin/python3 -m unittest tests.test_hybrid_live -v
```

只有 live 测试和压测都通过后，才能把 `WEKNORA_AGENT_ROUTE_ENABLED` 改为 `true` 并重建 gateway。命令不得回显 `.env` 内容或检索正文。

## Health and alerts

Check every five minutes:

- both containers are running and not restart-looping;
- the Gateway log contains one successful Feishu WebSocket connection;
- WeKnora Agent error/timeout rate;
- model 429/5xx rate and P95 turn duration;
- `/opt/data` volume usage, SQLite write health, and cleanup failures;
- rejected policy calls, approval timeouts, and citation fallback rate.
- Agent session mapping/claim age, request failures by error code, retries,
  and cleanup failure count.

Useful commands:

```bash
docker compose ps
docker compose logs --since=15m hermes-gateway
docker compose logs --since=24h hermes-cleanup
docker system df
docker compose exec hermes-gateway hermes gateway status
```

## Backup and restore

Stop writes for a consistent full-volume backup:

```bash
docker compose stop hermes-gateway hermes-cleanup
docker run --rm -v hermes-new-employee-agent_hermes-data:/data:ro -v "$PWD/backups:/backup" alpine tar czf /backup/hermes-data.tgz -C /data .
docker run --rm -v hermes-new-employee-agent_hermes-sessions:/data:ro -v "$PWD/backups:/backup" alpine tar czf /backup/hermes-sessions.tgz -C /data .
docker run --rm -v hermes-new-employee-agent_hermes-feedback:/data:ro -v "$PWD/backups:/backup" alpine tar czf /backup/hermes-feedback.tgz -C /data .
docker compose start hermes-cleanup hermes-gateway
```

Before restoring, stop both services and preserve the current volumes. Restore only into empty replacement volumes, verify ownership, then start cleanup followed by Gateway. Never restore data older than the agreed 30-day retention window without explicit authorization.

For online SQLite diagnostics:

```bash
docker compose exec hermes-gateway python -c "import sqlite3; c=sqlite3.connect('/opt/data/feedback/feedback.db'); print(c.execute('pragma integrity_check').fetchone()[0])"
```

Do not run `VACUUM` while Gateway writes are active. Schedule it during a maintenance window after a backup.

## Upgrade and rollback

1. Resolve the new official image manifest digest and update `HERMES_IMAGE` without using `latest`.
2. Run all offline, Go source-contract, live-contract, security, and 10-user load tests.
3. Back up volumes and build a new derived image tag.
4. Deploy to the project-member environment first and observe for 24 hours.
5. Promote without widening tool permissions.

Rollback by restoring the previous `HERMES_IMAGE` and derived image tag, then running `docker compose up -d --no-build`. Database migrations in this package are additive; if a future migration is not backward compatible, its change must include a tested down-migration or a pre-upgrade snapshot restore procedure.

For an immediate route rollback set `WEKNORA_AGENT_ROUTE_ENABLED=false` and
restart the gateway. This preserves mappings and feedback for diagnosis while
all new questions use the atomic path.

## Incident handling

- Feishu is silent: verify the app is published, WebSocket mode is selected, only one instance uses the App ID, and `im.message.receive_v1` is subscribed.
- Approval card error 200340: enable Interactive Card and subscribe to `card.action.trigger`.
- WeKnora 401/403: rotate the dedicated key and confirm tenant/knowledge-base scope; do not fall back to an administrator key.
- Model 429: reduce concurrency or request provider quota; retain the ten-session cap.
- SQLite unhealthy: final text answers may continue, but feedback must be marked unavailable; check disk, ownership, integrity, and WAL files.
- Missing/unknown citations: return the safe “未找到可靠依据” response and inspect source metadata. Do not disable citation enforcement.
- Disk pressure: stop ingestion or traffic first, run the cleanup service once, then investigate volume growth. Do not manually delete active Session files.
- Manual payload-cache clear: run a dry run first, then clear only completed/failed Agent request payloads:

```bash
docker compose exec hermes-gateway /usr/bin/python3 /opt/hermes-overlay/scripts/clear_agent_cache.py --dry-run
docker compose exec hermes-gateway /usr/bin/python3 /opt/hermes-overlay/scripts/clear_agent_cache.py
```

  Do not add `--include-mappings` unless you intentionally want to reset
  Hermes-WeKnora session continuity; if used, prefer also adding
  `--delete-remote-sessions` so remote WeKnora sessions are not orphaned.

## Pilot gates

1. Project members validate all 50 standard questions and failure cases.
2. Five new employees use the bot for one week.
3. Required gates: source validity 100%, unsupported enterprise conclusions 0%, cross-session leakage 0, high-risk unapproved execution 0, and at least 85% accepted answer correctness.
4. Confirm 95% of ordinary questions finish within 60 seconds using measured Feishu timestamps.
5. Adjust knowledge content, retrieval parameters, and prompts from feedback. Do not expand tool permissions during the pilot.

## Known fixed-version gaps

- `agent.gateway_timeout` is an inactivity timeout, not a strict whole-turn wall-clock deadline.
- The custom feedback card payload and store are implemented, but the pinned Hermes plugin API cannot attach a custom card to the final Feishu response. A reviewed adapter extension is required before feedback is considered end-to-end complete.
- Side-effect tools that cannot guarantee per-call native approval are disabled rather than executed through a custom bypass.
- The cleanup container deletes expired local payload rows every six hours and
  inactive Hermes-to-WeKnora mappings after seven days. It attempts to delete
  the remote WeKnora session before removing a local mapping; failed remote
  deletes leave the local mapping for the next cleanup retry.
- Hermes schema changes must be applied in the pinned release's documented
  order before this plugin's forward-only SQLite migrations 001 through 006.
  Do not reorder or manually mark migrations complete; snapshot first and test
  an old 001-005 database upgrade.
- The repository baseline Elasticsearch-backed tests can fail when the local ES
  test service/index fixtures are unavailable. Record that environmental
  baseline separately; it is not evidence that this deployment's offline suite
  or hybrid route passed.
