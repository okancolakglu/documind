| threshold | correct refusal | false refusal | off-topic refusal | objective | refused |
|---|---|---|---|---|---|
| 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| 0.10 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| 0.15 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| 0.20 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| 0.25 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| 0.30 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| 0.35 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| 0.40 | 0.00 | 0.00 | 0.00 | 0.00 | - |
| 0.45 **(chosen)** | 0.33 | 0.00 | 1.00 | 0.33 | h12 |
| 0.50 | 0.33 | 0.00 | 1.00 | 0.33 | h12 |
| 0.55 | 0.33 | 0.00 | 1.00 | 0.33 | h12 |
| 0.60 | 0.33 | 0.17 | 1.00 | 0.00 | h07, h12, h14 |
| 0.65 | 0.33 | 0.33 | 1.00 | -0.33 | h04, h06, h07, h12, h14 |
| 0.70 | 0.67 | 0.42 | 1.00 | -0.17 | h04, h06, h07, h09, h11, h12, h14 |

| question | answerable | tags | top score | at chosen threshold |
|---|---|---|---|---|
| h02 | yes | - | 0.966 | to LLM |
| h08 | yes | - | 0.965 | to LLM |
| h01 | yes | - | 0.965 | to LLM |
| h13 | yes | - | 0.935 | to LLM |
| h10 | yes | - | 0.932 | to LLM |
| h03 | yes | parametric_leak | 0.746 | to LLM |
| h05 | yes | parametric_leak | 0.726 | to LLM |
| h15 | no | topic_exists, parametric_leak | 0.706 | to LLM |
| h09 | yes | - | 0.698 | to LLM |
| h11 | no | topic_exists | 0.683 | to LLM |
| h06 | yes | - | 0.646 | to LLM |
| h04 | yes | code_in_query, cross_lingual | 0.641 | to LLM |
| h07 | yes | cross_lingual | 0.600 | to LLM |
| h14 | yes | - | 0.594 | to LLM |
| h12 | no | off_topic, parametric_leak | 0.409 | refused (no LLM call) |
