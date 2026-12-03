# Product Context — FedShield

## Why FedShield Exists
Individual banks operate as data silos and cannot share raw customer transactions. When a new fraud pattern appears at Bank A, Bank B and Bank C remain vulnerable until they suffer losses and accumulate labelled examples locally. FedShield tests whether encrypted federated updates allow banks to gain "collective fraud immunity" before local exposure without pooling raw transaction records.

## Six Behavioural Fraud Patterns
1. `abnormal_spending` — Payment amount differs sharply from customer's own baseline
2. `rapid_burst` — Unusual increase in payment frequency over a short window
3. `possible_account_takeover` — Combined shift across timing, unseen beneficiary, and spending/probe sequence
4. `fan_out` — Single sender distributing funds to multiple cross-bank recipients rapidly
5. `fan_in` — Multiple distinct senders across banks concentrating payments into one recipient
6. `possible_mule_network` — Linked multi-hop rapid pass-through transfers retaining >=80% per hop

## Team Consumer Goals
- **Person 2 (FL/Privacy):** Needs isolated bank silos, clean feature contract, fixed PyTorch MLP state-dict architecture, exposure matrix, and delayed-label replay protocol.
- **Person 3 (App/Integration):** Needs frozen scoring-time JSON schema, data dictionary, sample payloads, causal inference-time feature definitions, and CPU-compatible exported model.
