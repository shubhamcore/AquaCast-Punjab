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
4. **What is measured?** Supplied station rainfall, temperature, manual readings and the newly sourced six-hourly Punjab groundwater telemetry sample.
5. **Is there an actual reading every day?** The district daily water-level series is reconstructed.
6. **How old is the input?** Forecast Lab shows the last input date and its age.
7. **Does weather refresh the groundwater?** The optional five-day district forecast updates the active seasonal irrigation scenario. The groundwater reference date stays fixed.
8. **Which horizons are supported?** 30, 60 and 90 days.
9. **How are models compared?** Identical reconstructed targets and origins against persistence, seasonal naive and linear trend.
10. **What is R²?** A measure of variance explained relative to a constant-mean comparison.
11. **Is the checkpoint field validated?** The released adaptive points now have a retrospective conditional well-change test at one origin. Checkpoint-specific prospective accuracy is open.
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
27. **Can you stress prices and yields?** Yes, through three monthly ledgers with yield, prices, input costs, weather-related pumping and payment timing.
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
42. **How many actual well readings did you find?** The original manual inventory had 31 readings in 10 wells. The frozen October district check adds 160 matched station/horizon comparisons at 88 wells, using 1,093 underlying timestamp rows. The new station-baseline study covers 158 stations and 176 held-out station/horizon pairs.
43. **Is interval coverage a point accuracy score?** Coverage measures the fraction inside an interval. Compare width and RMSE separately. The original Sangrur 30-day band covered 4 of 34 wells and the seasonal district band covered none. Separate station persistence in Sangrur covered 43/45 later pairs at a 2.22 m width.
44. **Where did calibration fall short?** Seasonal calibration reduced mean width from 0.497 to 0.463 m across 18 historical cells. Twelve still covered every target, and all six station comparisons had worse coverage after narrowing.
45. **Why does the model choice change?** Ranking uses earlier district- and horizon-specific error. Seasonal change can outperform an LSTM.
46. **What physically caps pumping?** Measured discharge times available hours, with a more conservative guardrail for a stressed intake or stale signal. The 18,000 m³ cap applies to normal, moderate and severe drought. Retain fails the latter two.
47. **Can higher profit conceal a shortfall?** Yes. Enter opening cash and reserve to check monthly balances before harvest.
48. **Does the balanced option maximize profit?** It weighs after-debt cash 45%, water 35% and climate emissions 20% after feasibility filters.
49. **What if the farmer wants income first?** Choose Maximum Income and compare the change in withdrawals and affordability against Balanced Sustainability.
50. **How much does the new balanced example gain?** Modelled pumping falls 5,230 m³/year with a normal year-one advantage of just INR 136. The historical cotton alternative lost approximately INR 6,450 in year one.
51. **Does that justify switching?** It depends on the farmer's priorities. The new reference case has INR 30,470 five-year NPV; severe year-one cash is negative INR 42,237. An adviser and grower must check actual constraints.
52. **What market check matters most in this demo?** The new balanced option includes maize, oilseeds and pulses. Verify actual prices and buyers. Expanding cotton additionally requires local suitability and a current dated offer.
53. **Can I reproduce the displayed numbers?** Load the 2 ha Sangrur demo and match the scenario ID in deck_facts.json. Download its CSV and compare with the PDF and Phone.
54. **What happens on loss of internet?** The Windows release calculates locally. Weather refresh, online map tiles and external sharing need a connection.
55. **How do you prevent private data going into the public repository?** Scenarios are saved as user-controlled local downloads. The supplied case is illustrative; keep interviews outside of public release files.

## Three-minute stage card

| Time | Action | Say or show |
|---|---|---|
| 0:00–0:25 | Load demo for Sangrur, 2 ha | “Can this grower cut pumping and still afford the change?” The grower is illustrative. |
| 0:25–0:50 | Show the dated 90-day provider and reference | Reconstructed district skill and measured well coverage answer different questions. |
| 0:50–1:25 | Compare Balanced Sustainability with Maximum Income | Balanced cuts modelled pumping from 18,000 to 12,770 m³/year. The table lets the grower choose a different priority. |
| 1:25–1:55 | Read first-year cash and the switching cost | Annual cash is about INR 141,102. After INR 10,000 transition cost, year one gives INR 131,102 against INR 130,966 for keeping the current rotation. Show the severe year-one loss of INR 42,237 and the one-month delay that reverses the relative advantage by moving receipts out of year one. |
| 1:55–2:30 | Apply plan, open Punjabi Phone and compare ID | Point to the same year-one cash and EMI. Use the preview offline. |
| 2:30–3:00 | Open the PDF and close on field evidence | “I would ask a local buyer for a quote and verify the intended action with the farmer and adviser.” |

For a longer demo use the Climate Twin to change rain from normal to −20%, then show the updated pumping. In a separate scenario enter a measured depth close to intake or a reserve the opening cash cannot cover; explain why the planner can recommend deferral. Keep a second screen with the slides and generated PDF ready. Use current deck_facts.json as the numerical reference.
