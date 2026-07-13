ARG HERMES_IMAGE=nousresearch/hermes-agent:v2026.7.1
FROM ${HERMES_IMAGE}

USER root

# Feishu is a required platform for this deployment. Bake its adapter SDK into
# the immutable runtime instead of relying on a first-start network install.
RUN uv pip install --python /opt/hermes/.venv/bin/python lark-oapi==1.5.3

COPY plugins/ /opt/hermes-overlay/plugins/
COPY scripts/ /opt/hermes-overlay/scripts/
COPY skills/ /opt/hermes-overlay/skills/
COPY config/config.yaml /opt/hermes-overlay/config.yaml
COPY config/agent-context.md /opt/hermes-overlay/agent-context.md
COPY docker/patch_feishu_answer_card.py /opt/hermes-overlay/patch_feishu_answer_card.py
COPY docker/50-enterprise-overlay /etc/cont-init.d/50-enterprise-overlay

RUN python /opt/hermes-overlay/patch_feishu_answer_card.py

RUN chmod 0755 /etc/cont-init.d/50-enterprise-overlay && \
    chmod -R a+rX /opt/hermes-overlay
