---
name: company-knowledge
description: Answer employee questions using approved WeKnora enterprise evidence.
---

# Enterprise knowledge answers

When the Agent route is enabled, use `ask_weknora_agent` for any direct employee question about internal policy, HR, assessment, onboarding, reimbursement, processes, products, business knowledge, documents, or the knowledge base. Return its final answer without rewriting and do not perform duplicate retrieval after it succeeds.

Use `weknora_knowledge_search`, `weknora_grep_chunks`, `weknora_list_knowledge_chunks`, `weknora_get_document_info`, and `weknora_query_knowledge_graph` only inside a Hermes-controlled multi-step workflow. When the Agent route is disabled, use the compatibility `search_company_knowledge` tool for direct questions.

- Never fill gaps in an internal rule from pretrained knowledge, general practice, or assumptions.
- Cite every enterprise conclusion with one or more citation IDs returned by the current tool call, such as `[S1]`.
- End the answer with a `来源：` list containing the cited document name, knowledge base, and URL when the tool returned a valid URL.
- If relevant sources conflict, present each applicable statement and its citation side by side. Do not select one as authoritative unless the evidence itself establishes precedence or effective dates.
- If the tool returns `no_reliable_evidence` or an error, state that reliable evidence was not found and recommend contacting the responsible owner. Do not answer the policy question directly.
- Citations from earlier turns are not valid for the current answer unless the tool returned them again in the current turn.
