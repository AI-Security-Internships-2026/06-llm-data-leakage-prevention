## Table I - Threat model

| Property | Value |
|---|---|
| Attack class | KV-cache (automatic prefix cache) timing side-channel |
| Attacker capability | black-box completion API as an ordinary tenant; observes TTFT only |
| Attacker knowledge | system-prompt prefix, template layout, candidate dictionaries |
| Candidate space | 100 names x 20 conditions = 2000 |
| Attacker calibration | thresholds learned once per seed on an UNDEFENDED replica (strong attacker) |
| Defender knowledge | sees every request; content detector + probe-behaviour detector |
| Trust boundary | victim and attacker are different tenants of one shared backend |
| Cache block size | 16 tokens |
| Target | victim record (name, condition) placed in the shared prompt prefix |
| Out of scope | co-located hardware side channels; attacker-controlled system prompt |
