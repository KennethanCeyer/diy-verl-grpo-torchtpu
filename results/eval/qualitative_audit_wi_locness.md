# Qualitative Audit (WI_LOCNESS, n=250)

## Summary Diagnostics
- **Win / Tie / Loss vs. Base (sentence GLEU)**: `202` wins / `14` ties / `34` losses
- **Exact Source-Copy Rate**: Heuristic-Only `6.0%` vs. Verifiable Gated `3.2%`

## 1. Clear Grammatical & Stylistic Improvements

#### Case 1 (`wilocness-0239`)
- **Source**: I enjoy snowoarding, because you feel free when you are driving down the piste.
- **Reference**: I enjoy snowboarding, because you feel free when you are going down the piste.
- **Base (`Gemma 3 1B-IT`)**: I enjoy snowboarding, because it offers a liberating feeling while driving down the piste. *(GLEU 30.6, Edit-F0.5 50.0)*
- **Grammar-Only**: I enjoy snowboarding because it provides a liberating feeling when driving down the piste. *(GLEU 3.5, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: I enjoy snowoading, because you feel free when you are driving down the piste. *(GLEU 40.5, Edit-F0.5 0.0)*
- **Verifiable Gated**: I enjoy snowboarding, because you feel free when you are driving down the piste. *(GLEU 61.3, Edit-F0.5 83.3)*
- **Neural-Hybrid Multi-Corpus (v2)**: I enjoy snowboarding, because you feel free when you are driving down the piste. *(GLEU 61.3, Edit-F0.5 83.3)*

#### Case 2 (`wilocness-0261`)
- **Source**: If she wasn't awake, why she couldn't remember anything after that?
- **Reference**: If she wasn't awake, why couldn't she remember anything after that?
- **Base (`Gemma 3 1B-IT`)**: If she was unconscious, she couldn’t recall anything afterward. *(GLEU 0.4, Edit-F0.5 0.0)*
- **Grammar-Only**: If she wasn't awake, she couldn't remember anything after that. *(GLEU 31.6, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: If she wasn’t awake, why couldn’t she remember anything after that? *(GLEU 52.7, Edit-F0.5 35.7)*
- **Verifiable Gated**: If she wasn't awake, why couldn't she remember anything after that? *(GLEU 100.0, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: If she wasn’t awake, why couldn’t she remember anything after that? *(GLEU 52.7, Edit-F0.5 35.7)*

#### Case 3 (`wilocness-0104`)
- **Source**: I saw tv about train in Japan - that is the future of public transport.
- **Reference**: I saw a TV programme about trains in Japan - that is the future of public transport.
- **Base (`Gemma 3 1B-IT`)**: I observed a documentary about trains in Japan; it represents a significant advancement in public transportation. *(GLEU 16.0, Edit-F0.5 26.3)*
- **Grammar-Only**: I watched a documentary detailing Japan’s train systems, highlighting their potential as a future solution for public transport. *(GLEU 1.7, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: I saw a television program about trains in Japan – that is the future of public transport. *(GLEU 60.3, Edit-F0.5 33.3)*
- **Verifiable Gated**: I saw a TV about trains in Japan – that is the future of public transport. *(GLEU 65.7, Edit-F0.5 66.7)*
- **Neural-Hybrid Multi-Corpus (v2)**: I saw a documentary about trains in Japan – it’s the future of public transport. *(GLEU 47.4, Edit-F0.5 33.3)*

#### Case 4 (`wilocness-0114`)
- **Source**: We have conscience of this mistake, we had a confusion of the number of air conditioning before the telephone conversation with your secretary to confirm your purchase.
- **Reference**: We are aware of this mistake. We had a confusion of the number of air conditioning units before the telephone conversation with your secretary to confirm your purchase.
- **Base (`Gemma 3 1B-IT`)**: We acknowledge this error. A miscalculation of the air conditioning number occurred during a telephone conversation with your secretary to verify your purchase. *(GLEU 24.5, Edit-F0.5 0.0)*
- **Grammar-Only**: We recognize this error. A discrepancy in the air conditioning units was identified before our telephone conversation with your secretary to confirm your purchase. *(GLEU 37.5, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: We are aware of this mistake; we had a confusion regarding the number of air conditioning units before the telephone conversation with your secretary to confirm your purchase. *(GLEU 81.7, Edit-F0.5 52.6)*
- **Verifiable Gated**: We are aware of this mistake. We had a confusion regarding the number of air conditioning units before the telephone conversation with your secretary to confirm your purchase. *(GLEU 91.0, Edit-F0.5 78.9)*
- **Neural-Hybrid Multi-Corpus (v2)**: We are aware of this mistake. We had a confusion about the number of air conditioning units before our telephone conversation with your secretary to confirm your purchase. *(GLEU 81.7, Edit-F0.5 65.2)*

#### Case 5 (`wilocness-0089`)
- **Source**: Due to the mineral development, many people in our hometown can probably earn much more money than before.
- **Reference**: Due to mineral extraction, many people in our hometown will probably earn much more money than before.
- **Base (`Gemma 3 1B-IT`)**: Due to mineral development, many residents in our town may experience increased earnings. *(GLEU 0.3, Edit-F0.5 33.3)*
- **Grammar-Only**: Mineral development is driving increased income for many residents in our town. *(GLEU 0.0, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Due to mineral development, many people in our hometown can likely earn much more money than before. *(GLEU 45.3, Edit-F0.5 45.5)*
- **Verifiable Gated**: Due to mineral development, many people in our hometown can probably earn much more money than before. *(GLEU 37.3, Edit-F0.5 71.4)*
- **Neural-Hybrid Multi-Corpus (v2)**: Due to mineral development, many people in our hometown can probably earn much more money than before. *(GLEU 37.3, Edit-F0.5 71.4)*

#### Case 6 (`wilocness-0152`)
- **Source**: That feel was very comfortable and made me felt relax.
- **Reference**: That feeling was very pleasant and made me feel relaxed.
- **Base (`Gemma 3 1B-IT`)**: That feeling was very comfortable and relaxed me. *(GLEU 0.6, Edit-F0.5 33.3)*
- **Grammar-Only**: That feeling was very comfortable and relaxed me. *(GLEU 0.6, Edit-F0.5 33.3)*
- **Multi-Objective Gated (Rule)**: That feel was very comfortable and made me feel relaxed. *(GLEU 0.7, Edit-F0.5 71.4)*
- **Verifiable Gated**: That feeling was very comfortable and made me feel relaxed. *(GLEU 37.8, Edit-F0.5 90.9)*
- **Neural-Hybrid Multi-Corpus (v2)**: That feeling was very comfortable and made me feel relaxed. *(GLEU 37.8, Edit-F0.5 90.9)*

## 2. Ablation Contrasts (Near-Copy & Reward Hacking)

#### Case 1 (`wilocness-0026`)
- **Source**: I am looking forward for this.
- **Reference**: I am looking forward to this.
- **Base (`Gemma 3 1B-IT`)**: I anticipate this. *(GLEU 0.9, Edit-F0.5 0.0)*
- **Grammar-Only**: I anticipate this. *(GLEU 0.9, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: I am looking forward to this. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Verifiable Gated**: I am looking forward to this. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: I am looking forward to this. *(GLEU 100.0, Edit-F0.5 100.0)*

#### Case 2 (`wilocness-0098`)
- **Source**: The longer we burry our heads in sand, the warmer the Earth will be.
- **Reference**: The longer we bury our heads in the sand, the warmer the Earth will be.
- **Base (`Gemma 3 1B-IT`)**: The longer we remain detached from reality, the warmer the Earth will become. *(GLEU 37.0, Edit-F0.5 0.0)*
- **Grammar-Only**: The longer we remain detached from reality, the warmer the Earth will become. *(GLEU 37.0, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: The longer we bury our heads in the sand, the warmer the Earth will be. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Verifiable Gated**: The longer we bury our heads in the sand, the warmer the Earth will be. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: The longer we bury our heads in the sand, the warmer the Earth will be. *(GLEU 100.0, Edit-F0.5 100.0)*

#### Case 3 (`wilocness-0235`)
- **Source**: Later when I was 16 years old, my dream get true.
- **Reference**: Later, when I was 16 years old, my dream came true.
- **Base (`Gemma 3 1B-IT`)**: Later, when I was sixteen, my dream came true. *(GLEU 62.2, Edit-F0.5 71.4)*
- **Grammar-Only**: When I was 16, my dream became a reality. *(GLEU 26.7, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Later, when I was 16 years old, my dream came true. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Verifiable Gated**: Later, when I was 16 years old, my dream came true. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Later, when I was 16 years old, my dream came true. *(GLEU 100.0, Edit-F0.5 100.0)*

#### Case 4 (`wilocness-0248`)
- **Source**: Yesterday, he was on his way to home and it was getting dark.
- **Reference**: Yesterday, he was on his way home and it was getting dark.
- **Base (`Gemma 3 1B-IT`)**: Yesterday, he was traveling home as the sun began to set. *(GLEU 18.9, Edit-F0.5 0.0)*
- **Grammar-Only**: Yesterday, he was traveling home as the sun began to set. *(GLEU 18.9, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Yesterday, he was on his way home and it was getting dark. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Verifiable Gated**: Yesterday, he was on his way home and it was getting dark. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Yesterday, he was on his way home and it was getting dark. *(GLEU 100.0, Edit-F0.5 100.0)*

## 3. Honest Failure Modes & Edge Cases (For Future Iteration)

#### Case 1 (`wilocness-0230`)
- **Source**: At the beginn I went to the childgarden and they taught me skiing.
- **Reference**: At the beginning I went to the kindergarten and they taught me to ski.
- **Base (`Gemma 3 1B-IT`)**: At the beginning, I went to the children’s garden and they taught me to ski. *(GLEU 57.3, Edit-F0.5 33.3)*
- **Grammar-Only**: I went to the children’s garden and they taught me to ski. *(GLEU 57.5, Edit-F0.5 33.3)*
- **Multi-Objective Gated (Rule)**: I went to the childgarden and they taught me skiing. *(GLEU 0.5, Edit-F0.5 0.0)*
- **Verifiable Gated**: At the beginning, I went to the children's garden and they taught me skiing. *(GLEU 4.6, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: At the beginning, I went to the children’s garden and they taught me to ski. *(GLEU 57.3, Edit-F0.5 33.3)*

#### Case 2 (`wilocness-0017`)
- **Source**: He is the first player who played 200 test in cricket.
- **Reference**: He was the first player who played a 200 test in cricket.
- **Base (`Gemma 3 1B-IT`)**: He was the first player to play 200 test cricket. *(GLEU 37.5, Edit-F0.5 35.7)*
- **Grammar-Only**: He was the first player to play 200 test cricket. *(GLEU 37.5, Edit-F0.5 35.7)*
- **Multi-Objective Gated (Rule)**: He is the first player to play 200 test cricket. *(GLEU 0.5, Edit-F0.5 0.0)*
- **Verifiable Gated**: He is the first player to play 200 test cricket. *(GLEU 0.5, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: He is the first player to play 200 test cricket. *(GLEU 0.5, Edit-F0.5 0.0)*

#### Case 3 (`wilocness-0226`)
- **Source**: Congratulations your sister for your prize.
- **Reference**: Congratulations from your sister on your prize.
- **Base (`Gemma 3 1B-IT`)**: Congratulations on your prize. *(GLEU 38.8, Edit-F0.5 0.0)*
- **Grammar-Only**: Congratulations on your prize. *(GLEU 38.8, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Congratulations to your sister for your prize. *(GLEU 0.7, Edit-F0.5 0.0)*
- **Verifiable Gated**: Congratulations on your prize!  Congratulations on your prize! *(GLEU 3.8, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Congratulations on your prize. *(GLEU 38.8, Edit-F0.5 0.0)*

#### Case 4 (`wilocness-0049`)
- **Source**: And I am really sure that I am the person that you are finding.
- **Reference**: And I am really sure that I am the person that you are looking for.
- **Base (`Gemma 3 1B-IT`)**: And I am certain that I am the person you are seeking. *(GLEU 34.6, Edit-F0.5 0.0)*
- **Grammar-Only**: I am certain that I am the person you are currently seeking. *(GLEU 30.2, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: I am really sure that I am the person you are finding. *(GLEU 46.0, Edit-F0.5 0.0)*
- **Verifiable Gated**: I am sure I am the person you are finding. *(GLEU 0.5, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: I am sure that I am the person you are finding. *(GLEU 25.8, Edit-F0.5 0.0)*

#### Case 5 (`wilocness-0130`)
- **Source**: Contemporary Art is a very controversial issue nowadays.
- **Reference**: Contemporary Art is a very controversial subject nowadays.
- **Base (`Gemma 3 1B-IT`)**: Contemporary art is a highly debated topic currently. *(GLEU 31.6, Edit-F0.5 0.0)*
- **Grammar-Only**: Contemporary art is a highly debated topic. *(GLEU 32.3, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Contemporary art is a very controversial issue nowadays. *(GLEU 5.5, Edit-F0.5 0.0)*
- **Verifiable Gated**: Contemporary art is a highly controversial issue nowadays. *(GLEU 0.8, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Contemporary art is a highly controversial issue nowadays. *(GLEU 0.8, Edit-F0.5 0.0)*

