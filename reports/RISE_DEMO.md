# RISE finals talking points

## Thirty seconds

Punjab farmers face two questions when they consider saving groundwater. How much could the new plan save, and can they afford the change? AquaCast compares crop and irrigation choices on the same farm, screens them against cash and repayment limits, and produces an advisory the farmer can share. Our pilot covers Sangrur, Ludhiana and Moga. We will show the financing decision live and explain exactly which evidence comes from measurements, reconstruction and simulation.

## Three minutes

1. **0:00–0:35.** Set Sangrur and 2 hectares. Explain that the default profile is illustrative. Show current annual pumping and the district replay reference date.
2. **0:35–1:20.** Analyze under a cash-only budget. Compare water savings and cash after debt. Quote the results directly from the app. Explain that financing and downside checks can block a water-saving option.
3. **1:20–2:10.** Apply a feasible alternative. Show the scenario ID, before/after groundwater, cash after debt and modelled emissions. Open Farmer Phone and match the ID. Show the Punjabi advisory and manual share.
4. **2:10–3:00.** Download the action plan. Show why the model evaluation is a reconstructed-series test, and describe the measured field data and local quote needed next.

## Five minutes

Use the first three minutes above. For minute four, compare the adaptive 30/60/90-day rolling-origin study with its persistence and seasonal baselines. Explain field validation and coverage. For minute five, enter an actual quote if supplied by a dealer, or label the edit an illustrative stress test. Close with the next measurable milestone: verify one dated farmer decision with an adviser and record a follow-up.

## Judges' questions

1. **What decision does it support?** Choosing a feasible crop/irrigation transition.
2. **Who uses it?** Farmers, advisers and regional planning teams through separate views.
3. **Where is the pilot?** Sangrur, Ludhiana and Moga.
4. **What is measured?** Supplied station rainfall, temperatures and manual well observations where recorded.
5. **Is there an actual reading every day?** The district daily water-level series is reconstructed.
6. **How old is the input?** Forecast Lab shows the last input date and its age.
7. **Does weather refresh the groundwater?** The optional five-day district forecast updates the active seasonal irrigation scenario. The groundwater reference date stays fixed.
8. **Which horizons are supported?** 30, 60 and 90 days.
9. **How are models compared?** Identical reconstructed targets and origins against persistence, seasonal naive and linear trend.
10. **What is R²?** A measure of variance explained relative to a constant-mean comparison.
11. **Is the checkpoint field validated?** Field validation is pending for both checkpoints.
12. **Why keep the original model?** It reproduces the historical replay users already tested.
13. **What changed in training?** The research checkpoint uses disjoint chronological windows and training-only scaling.
14. **What changed in reconstruction?** It fixes climate and groundwater calibration to the training cutoff and uses a training-fitted demand scale.
15. **How are intervals judged?** A dedicated calibration block sets the target radius. Two later outer folds score coverage and width against reconstructed depths.
16. **Can we use a new well reading?** Upload dated depths to inspect them and validate them externally before calibration.
17. **Does it forecast a private well?** Farm estimates use district priors and local scenario assumptions.
18. **Are the neighbour wells real?** Neighbour layouts used for simulation are synthetic.
19. **What about the well station map?** Station marks and estimated depths have separate provenance.
20. **Are depth bands official?** Depth bands are AquaCast thresholds. Official extraction bands are issued separately.
21. **What if water-saving equipment is too expensive?** The repayment and cash checks may exclude that candidate.
22. **Can the farmer use a quote?** Yes, the installed drip quote can replace the per-hectare estimate.
23. **Can a farmer avoid new debt?** Select No New Loan or enter a zero repayment limit.
24. **How are subsidies handled?** The farmer can enter a verified amount, capped at the eligible equipment cost.
25. **How do you avoid double-counting loan principal?** The series deducts EMI once and records cash down at the start.
26. **How are interest-free loans handled?** Principal is divided by the number of months.
27. **Can you stress prices and yields?** Yes, through joint percentage downside scenarios.
28. **Are the buyers verified?** Buyer and procurement confirmation is a field step.
29. **Can you guarantee crop income?** Income remains a scenario estimate and depends on yield, costs and realized price.
30. **How do reports match the screen?** PDF, CSV and JSON use the same finance object and scenario ID.
31. **Can the recipient receive WhatsApp advice?** The farmer can preview and manually share it in WhatsApp.
32. **Does the app automatically send messages?** Delivery is handled manually in the external client.
33. **Which languages are available?** English, Hindi and Punjabi in the Phone advisory.
34. **Do you need connectivity?** The packaged core demo runs locally, with online services opt-in.
35. **Are carbon credits issued?** Environmental outputs are modelled emissions estimates.
36. **What sets it apart?** Cash-limited decision screening tied to a groundwater and farm comparison.
37. **How do you expand?** Acquire and audit new district data, then validate locally before deployment.
38. **What did the first pilot prove?** Demonstrated software operation and calculation checks. Field outcomes are pending.
39. **What is the best first field test?** Record a dated farmer decision, check it with an adviser, then verify what happened.
40. **What would make it production-ready?** Held-out measured validation, verified local data and a supervised field pilot.
41. **Which provider runs for Sangrur at 90 days?** The chronological research LSTM won the earlier validation comparison for the latest configuration.
42. **How many actual well readings did you find?** Thirty-one unique station-date measurements from ten station series. The last reading was 1 January 2024.
43. **Is 94.6% coverage an accuracy score?** It is the fraction of reconstructed targets inside the selected 90-day interval in one Sangrur fold. Its full width is 0.401 m.
44. **Where did calibration fall short?** Moga's selected 90-day interval covered 83.2% in fold two. Some other intervals covered every target, so sharpness also needs review.
45. **Why does the model choice change?** Ranking uses earlier district- and horizon-specific error. Seasonal change can outperform an LSTM.
46. **What physically caps pumping?** Measured discharge times available hours, with a more conservative guardrail for a stressed intake or stale signal.
47. **Can higher profit conceal a shortfall?** Yes. Enter opening cash and reserve to check monthly balances before harvest.
48. **Does the balanced option maximize profit?** It weighs after-debt cash 45%, water 35% and climate emissions 20% after feasibility filters.
49. **What if the farmer wants income first?** Choose Maximum Income and compare the change in withdrawals and affordability against Balanced Sustainability.
50. **How much is the balanced example's year-one sacrifice?** About INR 6,450 versus keeping the current rotation, while modelled pumping falls by 6,976 m³/year.
51. **Does that justify switching?** It depends on the farmer's priorities. The five-year incremental equity NPV is approximately minus INR 4,804 under the default assumptions.
52. **What market check matters most in this demo?** The balanced option includes cotton. Confirm the local buyer, variety, harvest labour and sale price with an adviser before proposing a switch.
53. **Can I reproduce the displayed numbers?** Load the 2 ha Sangrur demo and match the scenario ID in deck_facts.json. Download its CSV and compare with the PDF and Phone.
54. **What happens on loss of internet?** The Windows release calculates locally. Weather refresh, online map tiles and external sharing need a connection.
55. **How do you prevent private data going into the public repository?** Scenarios are saved as user-controlled local downloads. The supplied case is illustrative; keep interviews outside of public release files.

## Three-minute stage card

| Time | Action | Say or show |
|---|---|---|
| 0:00–0:25 | Load demo for Sangrur, 2 ha | “Can this grower cut pumping and still afford the change?” The grower is illustrative. |
| 0:25–0:50 | Show the dated 90-day provider and reference | Reconstructed district skill and measured well coverage answer different questions. |
| 0:50–1:25 | Compare Balanced Sustainability with Maximum Income | Balanced cuts modelled pumping from 18,000 to 11,024 m³/year. The table lets the grower choose a different priority. |
| 1:25–1:55 | Read first-year cash and the switching cost | Annual cash is about INR 131,516. After INR 7,000 transition cost the first year gives about INR 124,516, below the INR 130,966 current plan. |
| 1:55–2:30 | Apply plan, open Punjabi Phone and compare ID | Point to the same year-one cash and EMI. Use the preview offline. |
| 2:30–3:00 | Open the PDF and close on field evidence | “I would ask a local buyer for a quote and verify the intended action with the farmer and adviser.” |

For a longer demo use the Climate Twin to change rain from normal to −20%, then show the updated pumping. In a separate scenario enter a measured depth close to intake or a reserve the opening cash cannot cover; explain why the planner can recommend deferral. Keep a second screen with the slides and generated PDF ready. Use current deck_facts.json as the numerical reference.
