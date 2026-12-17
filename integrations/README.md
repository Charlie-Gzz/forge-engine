# Integrations

Forge speaks the OpenAI chat API, so three earlier projects can sit in front of it or watch it. Each folder has
a patch for one project (or, for Switchyard, only a recipe: it needs no code change) and a README that says what
it changes and how to apply it. The patches are not merged into those projects; that is a separate decision.

| Project | What it does | What changes for Forge | Pinned commit |
|---|---|---|---|
| [Switchyard](switchyard/) | Routes OpenAI-style requests across inference replicas (Go router) | Nothing: Forge is registered as a replica URL | `5bc1b94` |
| [Bulwark](bulwark/) | Security gateway in front of an LLM (rules, classifier, PII checks) | New `openai-compatible` upstream, so Bulwark can guard Forge | `7826d7f` |
| [Fallwatch](fallwatch/) | Checks whether a GPU server is set up the way it should be | A rules file with Forge's metric names and startup line | `a0c42e5` |

The full chain (client, Bulwark, Switchyard, Forge) is in [switchyard/README.md](switchyard/README.md#full-chain).
