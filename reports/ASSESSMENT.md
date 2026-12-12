# Independent-style release assessment

This is a coding-agent review using the supplied 2.0 rubric. The reviewer also built the release. No external judge, agronomist or grower has scored it.

| Category | Max | 2.0 | 3.0 | Evidence and deduction |
|---|---:|---:|---:|---|
| Problem relevance | 10 | 10 | 10 | A dated farm transition connects pumping and household affordability. Real urgency still needs to be documented for the chosen farmer. |
| Innovation | 15 | 14 | 14 | A forecast-sensitive pump limit and seasonal cash screen can reject the same investment for different reasons. Differentiation has not been tested with adopters. |
| Features and functionality | 15 | 14 | 14 | Four screens, five providers, saved-case replay and finance exports. Verified market and equipment coverage is limited. |
| AI and forecasting | 15 | 10 | 12 | Five candidates, disjoint selection/calibration/outer evaluation and hashes. Temporal correlation, overcoverage and reconstructed targets limit inference. |
| Data quality and scientific validation | 15 | 10 | 10 | File-level inventory and dated well audit. No independent same-station outer observations or prospective validation. |
| UI/UX and farmer accessibility | 10 | 8 | 8 | Three-language phone flow and downloadable action plan. No genuine usability trial or accessibility certification. |
| Environmental and economic impact | 10 | 8 | 8 | Monthly liquidity and a negative-NPV water-saving example make the trade-off explicit. Real withdrawals, savings and receipts remain unmeasured. |
| Deployment and reliability | 5 | 4 | 4.5 | Windows runtime, source parity, regression suite and release checks. Free hosting can sleep and offline maps can lack basemaps. |
| Documentation and presentation | 5 | 4 | 4.5 | Editable 18-slide story, PDF, source-derived numbers, field protocol and 55 judge questions. Venue rehearsal and external review remain open. |
| **Total** | **100** | **82** | **85** | The clearest remaining opportunity is verification against a real decision and new measurements. |

**Nine out of ten would require evidence beyond this software audit.** Before showing the app, record one actual deadline, intended decision, local price or installed quote and the maximum affordable cash exposure. Show the grower two defensible alternatives, including retaining the original plan. Have an adviser check agronomic fit. Follow up on the date and record what actually happened, including a decision to defer or no added value. A phone interview works for that decision test. Pumped volume, receipts and forecast accuracy need measurements or documents over time.

**Audit discoveries addressed.** An independent pass through the decision path found crop-table returns that still used the reference maize price, a manual phone finance package after applying a plan, replay diagnostics using an active-provider frame, missing end-of-season liquidity timing, and a ranking based on approximate crop coefficients. The release uses exact farm outcomes for the final weighted comparison, prints the first-year cost relative to retaining the rotation, and fingerprints the model and data in the scenario ID. The public-vs-local export comparison checks for a stale hosted instance.
