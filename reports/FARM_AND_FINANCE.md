# Farm decision and financial stress · 3.2

The illustrative 2 ha Sangrur farm uses scenario 7430f71c9375, INR 10,000 transition cash, no new EMI, flood irrigation and a five-year term. The input prices and starting rotation are unchanged. 72 of 8,404 candidates pass the modeled constraints. The actual farmer's opening balance is unknown.

| Choice | Water normal / moderate / severe (m³) | Year-one INR | 5-year incremental NPV INR | Model checks |
|---|---|---|---|---|
| Retain current rotation | 18,000 / 18,529 / 20,116 | 130,966 | 0 | Fail |
| Maximum Income | 14,290 / 14,839 / 16,486 | 143,536 | 72,633 | Pass |
| Maximum Water Saving | 11,180 / 11,709 / 13,296 | 127,908 | 2,754 | Pass |
| Balanced Sustainability | 12,770 / 13,319 / 14,966 | 131,102 | 30,470 | Pass |
| Low Budget | 15,272 / 15,801 / 17,388 | 134,322 | 19,386 | Pass |
| No New Loan | 12,770 / 13,319 / 14,966 | 131,102 | 30,470 | Pass |
| Financially Safest | 11,180 / 11,709 / 13,296 | 127,908 | 2,754 | Pass |
| Lowest Climate Risk | 11,180 / 11,709 / 13,296 | 127,908 | 2,754 | Pass |
| Phased Transition | 15,346 / 15,875 / 17,462 | 130,417 | 5,290 | Pass |

The current farm is a counterfactual reference. Its cap is 18,000 m³ and its drought deficits are 529 and 2,116 m³. All eligible alternatives pass in all three cases. Balanced saves 5,230 m³ in normal weather, with a modeled year-one advantage of INR 136.07. The severe case loses INR 42,237 in year one and would need approximately INR 353,214 initially to avoid a negative balance over five repeated severe seasons. Actual household withdrawals, debt and the reserve can raise this requirement.

| case | plan_year1_INR | retain_year1_INR | difference_INR | parity_support_INR | full_term_opening_INR | new_EMI_INR | meets_EMI_limit |
|---|---|---|---|---|---|---|---|
| Normal | 131101.72 | 130965.65 | 136.07 | 0.0 | 156602.76 | 0.0 | True |
| Crop price -5% | 106336.29 | 102822.15 | 3514.14 | 0.0 | 156602.76 | 0.0 | True |
| Yield -5% | 106336.29 | 102822.15 | 3514.14 | 0.0 | 156602.76 | 0.0 | True |
| Cultivation cost +10% | 95210.94 | 87775.21 | 7435.72 | 0.0 | 171263.03 | 0.0 | True |
| Receipts one month later | 54700.12 | 130965.65 | -76265.53 | 76265.53 | 156602.76 | 0.0 | True |
| Switching cost +20% | 130591.8 | 130965.65 | -373.85 | 373.85 | 156772.74 | 42.49 | False |
| Severe combined downside | -42237.2 | -68421.21 | 26184.01 | 0.0 | 353213.76 | 0.0 | True |

A delayed payment can move summer revenue across the year boundary. The delay test measures liquidity and receipts in year one; a delayed sale is not automatically a lifetime loss. The 20% switching-cost overrun requires financing outside this cash-only farm's limit. The paired shocks use common conditions for both rotations. price_yield_parity.csv holds the reference rotation fixed and changes one proposed crop at a time. Example: maize at INR 19,135/t versus year-one parity at INR 19,122.85/t, just INR 12.15/t of headroom. Verify a dated farm-gate price, sale date and available working capital before committing. A positive NPV alone cannot cover a cash shortfall.
