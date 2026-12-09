| Sweep | depth | runs | hit rate on changes | previews received | mean preview bytes | bytes / correct frame | input-to-flip p50 ms | input-to-flip p95 ms |
|---|---|---|---|---|---|---|---|---|
| patches-blocks | 0 | 3 | 0.00 ± 0.00 | 0 ± 0 | n/a | 4193 ± 0 | 163 ± 1 | 164 ± 1 |
| patches-blocks | 3 | 3 | 0.94 ± 0.00 | 616 ± 18 | 2595 ± 211 | 26211 ± 3864 | 162 ± 1 | 163 ± 1 |
| patches-rectangle | 0 | 3 | 0.00 ± 0.00 | 0 ± 0 | n/a | 4192 ± 1 | 164 ± 2 | 165 ± 1 |
| patches-rectangle | 3 | 3 | 0.94 ± 0.00 | 629 ± 12 | 9364 ± 723 | 66102 ± 5606 | 161 ± 4 | 162 ± 4 |
| predictor-markov | 0 | 3 | 0.00 ± 0.00 | 0 ± 0 | n/a | 4242 ± 85 | 155 ± 14 | 156 ± 13 |
| predictor-markov | 3 | 3 | 0.94 ± 0.00 | 609 ± 32 | 7868 ± 1539 | 55649 ± 10760 | 163 ± 1 | 164 ± 1 |
| predictor-pacman | 0 | 3 | 0.00 ± 0.00 | 0 ± 0 | n/a | 4192 ± 1 | 163 ± 1 | 164 ± 1 |
| predictor-pacman | 3 | 3 | 0.94 ± 0.00 | 623 ± 19 | 9576 ± 70 | 65677 ± 2642 | 162 ± 0 | 163 ± 1 |

Target RTT 60.0 ms (measured 61.1 ms), downlink 12000 kbit/s. Mean ± sd over repeats. depth 0 is the no-speculation baseline in every sweep.
