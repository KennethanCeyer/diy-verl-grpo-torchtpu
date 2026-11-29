# Qualitative Audit (JFLEG, n=250)

## Summary Diagnostics
- **Win / Tie / Loss vs. Base (sentence GLEU)**: `221` wins / `4` ties / `25` losses
- **Exact Source-Copy Rate**: Heuristic-Only `0.0%` vs. Verifiable Gated `0.0%`

## 1. Clear Grammatical & Stylistic Improvements

#### Case 1 (`jfleg-0156`)
- **Source**: In my case , my yonger brother need to more than academic knowledge .
- **Reference**: In my case , my younger brother needs more than academic knowledge .
- **Base (`Gemma 3 1B-IT`)**: In my case, my younger brother needs more academic knowledge. *(GLEU 72.5, Edit-F0.5 71.4)*
- **Grammar-Only**: In my case, my younger brother requires more academic knowledge. *(GLEU 59.7, Edit-F0.5 35.7)*
- **Multi-Objective Gated (Rule)**: In my case, my younger brother needs to know more than academic knowledge. *(GLEU 69.1, Edit-F0.5 35.7)*
- **Verifiable Gated**: In my case, my younger brother needs more than academic knowledge. *(GLEU 94.0, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: In my case, my younger brother needs more than academic knowledge. *(GLEU 94.0, Edit-F0.5 100.0)*

#### Case 2 (`jfleg-0100`)
- **Source**: Also , I think we will thank this animals to everything that they have done to us no matter what .
- **Reference**: Also , no matter what , I think we will thank these animals for everything that they have done for us .
- **Base (`Gemma 3 1B-IT`)**: Also, we will express our gratitude to these animals for everything they have done for us, regardless of their actions. *(GLEU 30.7, Edit-F0.5 35.7)*
- **Grammar-Only**: We will express our gratitude to these animals for all they have done for us, irrespective of their actions. *(GLEU 25.9, Edit-F0.5 22.7)*
- **Multi-Objective Gated (Rule)**: Also, I think we will thank these animals for everything they have done to us, regardless of what they have done. *(GLEU 36.3, Edit-F0.5 41.7)*
- **Verifiable Gated**: Also, I think we will thank these animals for everything they have done for us, no matter what. *(GLEU 74.4, Edit-F0.5 83.3)*
- **Neural-Hybrid Multi-Corpus (v2)**: Also, we will thank these animals for everything they have done for us, no matter what. *(GLEU 58.0, Edit-F0.5 71.4)*

#### Case 3 (`jfleg-0144`)
- **Source**: second birds navigate by landmarks like river , coastlines , and moutains .
- **Reference**: Second , birds navigate by landmarks like rivers , coastlines , and mountains .
- **Base (`Gemma 3 1B-IT`)**: Birds navigate using landmarks such as rivers, coastlines, and mountains. *(GLEU 47.3, Edit-F0.5 27.8)*
- **Grammar-Only**: Second birds navigate using landmarks including rivers, coastlines, and mountains. *(GLEU 43.9, Edit-F0.5 35.7)*
- **Multi-Objective Gated (Rule)**: Second birds navigate by landmarks such as rivers, coastlines, and mountains. *(GLEU 53.4, Edit-F0.5 50.0)*
- **Verifiable Gated**: Second birds navigate by landmarks like rivers, coastlines, and mountains. *(GLEU 73.7, Edit-F0.5 90.9)*
- **Neural-Hybrid Multi-Corpus (v2)**: Second birds navigate by landmarks such as rivers, coastlines, and mountains. *(GLEU 53.4, Edit-F0.5 50.0)*

#### Case 4 (`jfleg-0070`)
- **Source**: In contrast , the speaker casts doubt on the conclusion .
- **Reference**: In contrast , the speaker casts a doubt on the conclusion .
- **Base (`Gemma 3 1B-IT`)**: The speaker questions the conclusion. *(GLEU 3.4, Edit-F0.5 30.0)*
- **Grammar-Only**: The speaker questions the conclusion. *(GLEU 3.4, Edit-F0.5 30.0)*
- **Multi-Objective Gated (Rule)**: In contrast, the speaker casts doubt on the result. *(GLEU 62.1, Edit-F0.5 65.0)*
- **Verifiable Gated**: In contrast, the speaker casts doubt on the conclusion. *(GLEU 88.2, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: In contrast, the speaker doubts the conclusion. *(GLEU 46.5, Edit-F0.5 65.0)*

#### Case 5 (`jfleg-0133`)
- **Source**: First , disking can be an alternative to prescribed burning .
- **Reference**: First , disking can be an alternative to prescribed burning .
- **Base (`Gemma 3 1B-IT`)**: First, discarding can be an alternative to prescribed burning. *(GLEU 70.8, Edit-F0.5 65.0)*
- **Grammar-Only**: Discarding can be an alternative to prescribed burning. *(GLEU 73.4, Edit-F0.5 65.0)*
- **Multi-Objective Gated (Rule)**: First, dismissing can be an alternative to prescribed burning. *(GLEU 70.8, Edit-F0.5 65.0)*
- **Verifiable Gated**: Disking can be an alternative to prescribed burning. *(GLEU 85.1, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Disking can be an alternative to prescribed burning. *(GLEU 85.1, Edit-F0.5 100.0)*

#### Case 6 (`jfleg-0072`)
- **Source**: Fo example , in this genaration people watch movies and listen to musics more than read books and novels .
- **Reference**: For example , in this generation , people watch movies and listen to music more than read books and novels .
- **Base (`Gemma 3 1B-IT`)**: For example, people now watch movies and listen to music more frequently than they read books and novels. *(GLEU 52.9, Edit-F0.5 53.6)*
- **Grammar-Only**: People increasingly watch movies and listen to music more than read books and novels. *(GLEU 37.7, Edit-F0.5 33.3)*
- **Multi-Objective Gated (Rule)**: Example, in this generation, people watch movies and listen to music more than read books and novels. *(GLEU 71.7, Edit-F0.5 66.7)*
- **Verifiable Gated**: For example, in this generation, people watch movies and listen to music more than read books and novels. *(GLEU 76.9, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: For example, people watch movies and listen to music more than they read books and novels. *(GLEU 67.7, Edit-F0.5 75.0)*

## 2. Ablation Contrasts (Near-Copy & Reward Hacking)

#### Case 1 (`jfleg-0017`)
- **Source**: For me it was great because I need to talk on the phone locally and nationally for long periods of time .
- **Reference**: For me , it was great because I need to talk on the phone locally and nationally for long periods of time .
- **Base (`Gemma 3 1B-IT`)**: For me, it was beneficial to communicate locally and nationally over extended periods. *(GLEU 15.9, Edit-F0.5 23.8)*
- **Grammar-Only**: It was beneficial to communicate locally and nationally over extended periods. *(GLEU 1.5, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: For me, it was great because I need to talk on the phone locally and nationally for long periods of time. *(GLEU 92.6, Edit-F0.5 100.0)*
- **Verifiable Gated**: For me, it was great because I need to talk on the phone locally and nationally for long periods of time. *(GLEU 92.6, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: For me, it was great because I needed to talk on the phone locally and nationally for long periods of time. *(GLEU 80.2, Edit-F0.5 55.6)*

#### Case 2 (`jfleg-0055`)
- **Source**: This inadequate amount of fuel force us to use less cars .
- **Reference**: This inadequate amount of fuel forces us to use less cars .
- **Base (`Gemma 3 1B-IT`)**: This insufficient fuel supply necessitates the use of fewer vehicles. *(GLEU 0.1, Edit-F0.5 0.0)*
- **Grammar-Only**: Insufficient fuel supply compels us to reduce vehicle usage. *(GLEU 0.4, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: This inadequate amount of fuel forces us to use less cars. *(GLEU 69.1, Edit-F0.5 100.0)*
- **Verifiable Gated**: This inadequate amount of fuel forces us to use less cars. *(GLEU 69.1, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: This inadequate amount of fuel forces us to use less cars. *(GLEU 69.1, Edit-F0.5 100.0)*

#### Case 3 (`jfleg-0085`)
- **Source**: I thought it is kind of ridicurous , but we have to do as tour guide said .
- **Reference**: I thought it was kind of ridiculous , but we have to do as tour guide said .
- **Base (`Gemma 3 1B-IT`)**: I found it somewhat amusing, but we must follow the tour guide’s instructions. *(GLEU 2.2, Edit-F0.5 0.0)*
- **Grammar-Only**: I found it somewhat amusing, but we must follow the tour guide’s instructions. *(GLEU 2.2, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: I thought it was kind of ridiculous, but we have to do as the tour guide said. *(GLEU 78.2, Edit-F0.5 100.0)*
- **Verifiable Gated**: I thought it was kind of ridiculous, but we have to do as the tour guide said. *(GLEU 78.2, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: I thought it was ridiculous, but we have to do as the tour guide said. *(GLEU 60.0, Edit-F0.5 45.5)*

#### Case 4 (`jfleg-0103`)
- **Source**: Last month , I needed to buy digtal-camera .
- **Reference**: Last month , I needed to buy a digital camera .
- **Base (`Gemma 3 1B-IT`)**: Last month, I needed to purchase a digital camera. *(GLEU 50.0, Edit-F0.5 0.0)*
- **Grammar-Only**: Last month, I needed to purchase a digital camera. *(GLEU 50.0, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Last month, I needed to buy a digital camera. *(GLEU 78.8, Edit-F0.5 100.0)*
- **Verifiable Gated**: Last month, I needed to buy a digital camera. *(GLEU 78.8, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Last month, I needed to buy a digital camera. *(GLEU 78.8, Edit-F0.5 100.0)*

## 3. Honest Failure Modes & Edge Cases (For Future Iteration)

#### Case 1 (`jfleg-0235`)
- **Source**: he also tells fact concepts to the students .
- **Reference**: He also teaches fact concepts to the students .
- **Base (`Gemma 3 1B-IT`)**: He also presents factual concepts to the students. *(GLEU 52.3, Edit-F0.5 0.0)*
- **Grammar-Only**: He explains factual concepts to the students. *(GLEU 52.2, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: He also tells facts to the students. *(GLEU 40.5, Edit-F0.5 0.0)*
- **Verifiable Gated**: He also tells students facts. He also tells students facts. *(GLEU 1.6, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: He also tells students about facts. *(GLEU 2.1, Edit-F0.5 0.0)*

#### Case 2 (`jfleg-0101`)
- **Source**: When I grow up , I start to understand what he said is quite right .
- **Reference**: When I grow up , I will start to understand what he said was quite right .
- **Base (`Gemma 3 1B-IT`)**: When I grow up, I will begin to understand what he said to be correct. *(GLEU 20.7, Edit-F0.5 0.0)*
- **Grammar-Only**: When I grow up, I will understand what he said to be correct. *(GLEU 20.6, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: When I grow up, I start to understand what he said is quite right. *(GLEU 1.7, Edit-F0.5 0.0)*
- **Verifiable Gated**: When I grow up, I start to understand what he said is quite right. *(GLEU 1.7, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: When I grow up, I start to understand what he said is quite right. *(GLEU 1.7, Edit-F0.5 0.0)*

#### Case 3 (`jfleg-0095`)
- **Source**: Reasons is pay for them and teach the more than other institute .
- **Reference**: The reasons for this are that their pay is higher and they are able to teach more than at the other institute .
- **Base (`Gemma 3 1B-IT`)**: Reasons for paying them and teaching them more than other institutions are justified. *(GLEU 11.8, Edit-F0.5 0.0)*
- **Grammar-Only**: Reasons for paying them and teaching them more than other institutions are justified. *(GLEU 11.8, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Reasons are paid for them and teach the more than other institutes. *(GLEU 3.4, Edit-F0.5 45.5)*
- **Verifiable Gated**: Reasons are paid for them and teach the more than other institute. *(GLEU 0.3, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Reasons are paid for them and teach more than other institutes. *(GLEU 38.0, Edit-F0.5 62.5)*

#### Case 4 (`jfleg-0126`)
- **Source**: New experiences to somebory is the same of the challenger and challenger is moviment , rason to some people been continue living .
- **Reference**: New experiences to somebody is the same as a challenge and the challenge is movement , which is the reason that some people have continued to live .
- **Base (`Gemma 3 1B-IT`)**: New experiences are similar to the challenger and challenger is moving, reasons for some people to continue living. *(GLEU 10.9, Edit-F0.5 20.8)*
- **Grammar-Only**: New experiences share similarities with the challenger and the challenger demonstrates consistent movement. Reasons for some individuals to maintain a lifestyle continue. *(GLEU 0.6, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: New experiences are the same for some people; the challenger and challenger are moving, reason for some people to continue living. *(GLEU 10.9, Edit-F0.5 20.8)*
- **Verifiable Gated**: New experiences are the same for someone; the challenger and challenger are moving, and some people have continued living. *(GLEU 4.5, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: New experiences are the same for everyone – the challenger and challenger are moving, and people continue to live. *(GLEU 4.1, Edit-F0.5 0.0)*

#### Case 5 (`jfleg-0142`)
- **Source**: The cutting the dead trees is called salvage logging .
- **Reference**: The cutting of dead trees is called salvage logging .
- **Base (`Gemma 3 1B-IT`)**: The practice of cutting down dead trees is known as salvage logging. *(GLEU 4.5, Edit-F0.5 0.0)*
- **Grammar-Only**: Salvage logging is the process of removing dead trees. *(GLEU 0.7, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: The cutting of dead trees is called salvage logging. *(GLEU 91.3, Edit-F0.5 100.0)*
- **Verifiable Gated**: Salvage logging is the process of cutting dead trees. *(GLEU 0.8, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: The cutting of dead trees is called salvage logging. *(GLEU 91.3, Edit-F0.5 100.0)*

