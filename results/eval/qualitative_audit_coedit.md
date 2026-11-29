# Qualitative Audit (COEDIT, n=250)

## Summary Diagnostics
- **Win / Tie / Loss vs. Base (sentence GLEU)**: `197` wins / `6` ties / `47` losses
- **Exact Source-Copy Rate**: Heuristic-Only `2.4%` vs. Verifiable Gated `1.6%`

## 1. Clear Grammatical & Stylistic Improvements

#### Case 1 (`coedit-0527`)
- **Source**: Concept design.
- **Reference**: Concept design
- **Base (`Gemma 3 1B-IT`)**: Concept design. *(GLEU 1.4, Edit-F0.5 0.0)*
- **Grammar-Only**: Concept development *(GLEU 8.6, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Concept design. *(GLEU 1.4, Edit-F0.5 0.0)*
- **Verifiable Gated**: Concept design *(GLEU 57.7, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Concept design *(GLEU 57.7, Edit-F0.5 100.0)*

#### Case 2 (`coedit-0140`)
- **Source**: Black were not allow to have property, political views or education.
- **Reference**: Blacks were not allowed to have property, political views, or education.
- **Base (`Gemma 3 1B-IT`)**: Black individuals were not permitted to possess property, political views, or education. *(GLEU 52.0, Edit-F0.5 26.3)*
- **Grammar-Only**: Black individuals were prohibited from owning property, expressing political views, or pursuing education. *(GLEU 20.7, Edit-F0.5 21.7)*
- **Multi-Objective Gated (Rule)**: Black were not permitted to have property, political views, or education. *(GLEU 67.0, Edit-F0.5 45.5)*
- **Verifiable Gated**: Black were not allowed to have property, political views, or education. *(GLEU 86.1, Edit-F0.5 90.9)*
- **Neural-Hybrid Multi-Corpus (v2)**: Black were not allowed to have property, political views, or education. *(GLEU 86.1, Edit-F0.5 90.9)*

#### Case 3 (`coedit-0212`)
- **Source**: until cases that valuation dropping down to $ 1.5B Nutanix will having an attractive P/S ratios of 5.3 taking into accounts a TTM revenues of $ 283M.
- **Reference**: In case that valuation drops down to $ 1.5B, Nutanix will have an attractive P/S ratio of 5.3, taking into account a TTM revenue of $ 283M.
- **Base (`Gemma 3 1B-IT`)**: Nutanix will achieve a favorable Price-to-Sales (P/S) ratio of 5.3, based on a Total Term Revenue (TTM) of $283 million. *(GLEU 20.1, Edit-F0.5 0.0)*
- **Grammar-Only**: Nutanix will attain a Price-to-Sales (P/S) ratio of 5.3, driven by a TTM of $283 million. *(GLEU 19.7, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Until cases that valuation drops to $1.5B, Nutanix will have an attractive P/S ratios of 5.3, considering a TTM revenues of $283M. *(GLEU 36.3, Edit-F0.5 41.7)*
- **Verifiable Gated**: Until cases that valuation drop to $1.5B, Nutanix will having an attractive P/S ratio of 5.3, taking into account a TTM revenues of $283M. *(GLEU 49.9, Edit-F0.5 71.4)*
- **Neural-Hybrid Multi-Corpus (v2)**: Until cases that valuation drop to $1.5B, Nutanix will have an attractive P/S ratio of 5.3, taking into account a TTM revenues of $283M. *(GLEU 65.2, Edit-F0.5 78.1)*

#### Case 4 (`coedit-0086`)
- **Source**: I bought one t-shirts and sunglasses with the summer.
- **Reference**: I bought one T-shirt and some sunglasses for the summer.
- **Base (`Gemma 3 1B-IT`)**: I purchased a t-shirt and sunglasses. *(GLEU 0.1, Edit-F0.5 0.0)*
- **Grammar-Only**: I purchased one t-shirt and sunglasses. *(GLEU 2.9, Edit-F0.5 33.3)*
- **Multi-Objective Gated (Rule)**: I bought one t-shirt and sunglasses with the summer. *(GLEU 4.2, Edit-F0.5 71.4)*
- **Verifiable Gated**: I bought one t-shirt and sunglasses for the summer. *(GLEU 68.8, Edit-F0.5 90.9)*
- **Neural-Hybrid Multi-Corpus (v2)**: I bought one t-shirt and sunglasses. *(GLEU 35.1, Edit-F0.5 45.5)*

#### Case 5 (`coedit-0080`)
- **Source**: Even though some other movie producers, such since Bollywood, have also developed, they is still behind the Hollywood.
- **Reference**: Even though some other movie producers, such as Bollywood, have also developed, they are still behind Hollywood.
- **Base (`Gemma 3 1B-IT`)**: Even though other movie producers, including Bollywood, have produced films, they remain behind Hollywood.
Bollywood’s production has not yet matched Hollywood’s output. *(GLEU 18.6, Edit-F0.5 18.5)*
- **Grammar-Only**: Bollywood producers, despite having developed independently, are still behind Hollywood. *(GLEU 19.7, Edit-F0.5 26.3)*
- **Multi-Objective Gated (Rule)**: Even though some other movie producers, such as Bollywood, have also developed, they are still behind Hollywood. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Verifiable Gated**: Even though some other movie producers, such as Bollywood, have also developed, they are still behind Hollywood. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Even though some other movie producers, such as Bollywood, have also developed, they are still behind Hollywood. *(GLEU 100.0, Edit-F0.5 100.0)*

#### Case 6 (`coedit-0390`)
- **Source**: Barbara Martinez.
- **Reference**: Barbara Martinez
- **Base (`Gemma 3 1B-IT`)**: Barbara Martinez.
Barbara Martinez. *(GLEU 0.1, Edit-F0.5 0.0)*
- **Grammar-Only**: Barbara Martinez *(GLEU 57.7, Edit-F0.5 100.0)*
- **Multi-Objective Gated (Rule)**: Barbara Martinez *(GLEU 57.7, Edit-F0.5 100.0)*
- **Verifiable Gated**: Barbara Martinez *(GLEU 57.7, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Barbara Martinez. *(GLEU 1.4, Edit-F0.5 0.0)*

## 2. Ablation Contrasts (Near-Copy & Reward Hacking)

#### Case 1 (`coedit-0485`)
- **Source**: useless
- **Reference**: Useless.
- **Base (`Gemma 3 1B-IT`)**: Ineffective. *(GLEU 8.6, Edit-F0.5 0.0)*
- **Grammar-Only**: The provided information is unproductive. *(GLEU 0.1, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Useless. *(GLEU 57.7, Edit-F0.5 100.0)*
- **Verifiable Gated**: Useless. *(GLEU 57.7, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Useless. *(GLEU 57.7, Edit-F0.5 100.0)*

#### Case 2 (`coedit-0514`)
- **Source**: At the beginning Rome saw the Goths as an advantages around their society.
- **Reference**: At the beginning, Rome saw the Goths as an advantage to their society.
- **Base (`Gemma 3 1B-IT`)**: At the beginning, Rome recognized the Goths as a benefit to their society. *(GLEU 49.4, Edit-F0.5 35.7)*
- **Grammar-Only**: Rome recognized the Goths as a benefit to its society. *(GLEU 2.8, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: At the beginning, Rome saw the Goths as an advantage to their society. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Verifiable Gated**: At the beginning, Rome saw the Goths as an advantage to their society. *(GLEU 100.0, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: At the beginning, Rome saw the Goths as an advantage to their society. *(GLEU 100.0, Edit-F0.5 100.0)*

#### Case 3 (`coedit-0527`)
- **Source**: Concept design.
- **Reference**: Concept design
- **Base (`Gemma 3 1B-IT`)**: Concept design. *(GLEU 1.4, Edit-F0.5 0.0)*
- **Grammar-Only**: Concept development *(GLEU 8.6, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Concept design. *(GLEU 1.4, Edit-F0.5 0.0)*
- **Verifiable Gated**: Concept design *(GLEU 57.7, Edit-F0.5 100.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Concept design *(GLEU 57.7, Edit-F0.5 100.0)*

#### Case 4 (`coedit-0027`)
- **Source**: The executive board meets quarterly to made critical decisions on direction, re-direction, and other pertinent concerns.
- **Reference**: The executive board meets quarterly to make critical decisions on direction, redirection, and other pertinent concerns.
- **Base (`Gemma 3 1B-IT`)**: The executive board meets quarterly to make critical decisions regarding direction, re-direction, and other pertinent matters. *(GLEU 44.4, Edit-F0.5 35.7)*
- **Grammar-Only**: The executive board meets quarterly to determine critical direction, re-direction, and other pertinent matters. *(GLEU 23.4, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: The executive board meets quarterly to make critical decisions on direction, re-direction, and other pertinent concerns. *(GLEU 68.9, Edit-F0.5 83.3)*
- **Verifiable Gated**: The executive board meets quarterly to make critical decisions on direction, re-direction, and other pertinent concerns. *(GLEU 68.9, Edit-F0.5 83.3)*
- **Neural-Hybrid Multi-Corpus (v2)**: The executive board meets quarterly to make critical decisions on direction, re-direction, and other pertinent concerns. *(GLEU 68.9, Edit-F0.5 83.3)*

## 3. Honest Failure Modes & Edge Cases (For Future Iteration)

#### Case 1 (`coedit-0113`)
- **Source**: Lunn: " You Must understand that Murdoch was a busy man he was always travels.
- **Reference**: Lunn: " You must understand that Murdoch was a busy man. He was always travelling.
- **Base (`Gemma 3 1B-IT`)**: Lunn: “You must understand that Murdoch was a busy man; he was always traveling.” *(GLEU 54.0, Edit-F0.5 0.0)*
- **Grammar-Only**: Murdoch was a busy man; he was always traveling. *(GLEU 25.6, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: You must understand that Murdoch was a busy man; he was always traveling. *(GLEU 54.1, Edit-F0.5 0.0)*
- **Verifiable Gated**: Lunn: "You must understand that Murdoch was a busy man; he was always traveling."



Lunn: "You must understand that Murdoch was a busy man; he was always traveling." *(GLEU 33.3, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Lunn: "You must understand that Murdoch was a busy man; he was always traveling." *(GLEU 68.6, Edit-F0.5 0.0)*

#### Case 2 (`coedit-0336`)
- **Source**: indexing and distributed data information and equipments requests from Customers, Colleagues and External regulator organisations.
- **Reference**: Indexing and distributing data information and equipment requests from customers, colleagues and external regulator organisations.
- **Base (`Gemma 3 1B-IT`)**: Indexing and distributed data information and equipment requests from customers, colleagues, and external regulatory organizations.

Requests for data indexing and distributed equipment information from customers, colleagues, and external regulatory organizations were received. *(GLEU 16.3, Edit-F0.5 27.8)*
- **Grammar-Only**: Indexing and distributed data information and equipment requests from customers, colleagues, and external regulatory organizations are handled. *(GLEU 32.2, Edit-F0.5 35.7)*
- **Multi-Objective Gated (Rule)**: Indexing and distributed data information and equipment requests from Customers, Colleagues, and External regulator organizations. *(GLEU 40.1, Edit-F0.5 35.7)*
- **Verifiable Gated**: Indexing and distributed data information and equipment needs from Customers, Colleagues, and External regulator organizations. *(GLEU 4.0, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Indexing and distributed data information and equipment requests from customers, colleagues, and external regulator organizations. *(GLEU 40.1, Edit-F0.5 35.7)*

#### Case 3 (`coedit-0133`)
- **Source**: The inter-optodes separation distances is considered 28mm in this designs, 16 EEG electrode are positioned in between optodes.
- **Reference**: The inter-optode separation is considered 28mm in this design; 16 EEG electrodes are positioned in between optodes.
- **Base (`Gemma 3 1B-IT`)**: The inter-optode separation distance is 28mm in this design. Eleven EEG electrodes are positioned between the optodes. *(GLEU 34.7, Edit-F0.5 31.2)*
- **Grammar-Only**: The inter-optode separation distance is 28mm in this design. Eleven EEG electrodes are positioned between the optodes. *(GLEU 34.7, Edit-F0.5 31.2)*
- **Multi-Objective Gated (Rule)**: The inter-optode separation distance is 28mm in this design, with 16 EEG electrodes positioned between the optodes. *(GLEU 26.4, Edit-F0.5 13.9)*
- **Verifiable Gated**: The inter-optode separation distance is 28mm in this design, with 16 EEG electrodes positioned between the optodes. *(GLEU 26.4, Edit-F0.5 13.9)*
- **Neural-Hybrid Multi-Corpus (v2)**: The inter-optode separation distance is 28mm in this design, with 16 EEG electrodes positioned between the optodes. *(GLEU 26.4, Edit-F0.5 13.9)*

#### Case 4 (`coedit-0132`)
- **Source**: including a few weeks within the storms, the Scruggs group had signed several hundred client, and was actively pursuing whistle-blowers.
- **Reference**: Within a few weeks of the storm, the Scruggs group had signed several hundred clients and was actively pursuing whistle-blowers.
- **Base (`Gemma 3 1B-IT`)**: The Scruggs group had signed several hundred clients during the storms and was actively pursuing whistleblowers. *(GLEU 41.7, Edit-F0.5 0.0)*
- **Grammar-Only**: The Scruggs group signed several hundred clients during the storms and was actively pursuing whistleblowers. *(GLEU 25.6, Edit-F0.5 0.0)*
- **Multi-Objective Gated (Rule)**: Including a few weeks during the storms, the Scruggs group had signed several hundred clients and was actively pursuing whistleblowers. *(GLEU 50.1, Edit-F0.5 31.2)*
- **Verifiable Gated**: The Scruggs group had signed several hundred clients, including several weeks during the storms, and was actively pursuing whistleblowers. *(GLEU 35.3, Edit-F0.5 0.0)*
- **Neural-Hybrid Multi-Corpus (v2)**: Including a few weeks of storms, the Scruggs group had signed several hundred clients and was actively pursuing whistleblowers. *(GLEU 58.7, Edit-F0.5 31.2)*

#### Case 5 (`coedit-0287`)
- **Source**: The meaning of ' mass ' were low-educated people who does not belongs over the members near aristocracy and ' Democrats ' being regarded as ' a mob of rioter '.
- **Reference**: The concept of " mass " refers to low-educated people who do not belongs to the aristocracy, and " Democrats " were regarded as " a mob of rioters. "
- **Base (`Gemma 3 1B-IT`)**: The meaning of “mass” was among low-educated individuals who did not belong to the aristocracy and Democrats were regarded as a mob of rioters. *(GLEU 16.9, Edit-F0.5 19.2)*
- **Grammar-Only**: Low-educated individuals constituted the group of people whose meaning was “mass,” while Democrats were perceived as a mob of rioters. *(GLEU 13.4, Edit-F0.5 12.5)*
- **Multi-Objective Gated (Rule)**: The meaning of ‘mass’ was among low-educated people who did not belong to the members near aristocracy, and ‘Democrats’ were regarded as a mob of rioters. *(GLEU 13.9, Edit-F0.5 20.8)*
- **Verifiable Gated**: The meaning of “mass” was among low-educated people who did not belong to the members near aristocracy, and Democrats were regarded as a mob of rioters. *(GLEU 13.9, Edit-F0.5 20.8)*
- **Neural-Hybrid Multi-Corpus (v2)**: The meaning of ‘mass’ was among low-educated people who did not belong to the aristocracy and Democrats were regarded as a mob of rioters. *(GLEU 19.7, Edit-F0.5 20.8)*

