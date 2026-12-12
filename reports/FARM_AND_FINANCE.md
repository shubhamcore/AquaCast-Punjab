# Farm and financial validation

## Annual farm water

Land area is normalized separately for each main crop season. Summer moong is limited by the rotation calendar and a 50% farm-area cap. A 2 ha farm can carry 4 cropped hectares across two seasons. Farm water demand combines reference crop irrigation, typical canal share, soil-dependent effective rain, irrigation method, residue handling and transplant timing. A 1 mm depth across 1 ha equals 10 m³. A dry scenario raises demand. When irrigation can meet it, crop income can remain unchanged. When a pump-volume or intake constraint binds, the planner rejects the crop plan. It does not invent a precise yield penalty for water-stressed fields.

The daily district rotation module uses seasonal crop coefficients and reference evapotranspiration. The annual farm twin uses a calibrated reference demand and perturbations around a 600 mm reference year. Its soil-retention fractions, delayed monsoon shortfall and water-use changes are illustrative. Root-zone retention and estimated deep recharge are separate allocations. Flow over the farm boundary, aquifer interference, actual application losses and crop-specific stress response at a given well need field data. Annual net pumping divided by area and specific yield estimates a closed-footprint storage change. The illustrative intake horizon is unsuitable as a prediction of pump failure.

The farm stress test covers normal, mild, severe and excess rain, a delayed monsoon, canal availability, irrigation method, soil, seasonal weather scope and crop coefficient stage. The physical checks include positive pumping, disjoint seasonal areas and field demand equal to groundwater plus canal supply. An actual pump discharge (m³/hour) and a finite annual operating allowance (hours) imply an annual volume limit. A dated district change plus interval radius can constrain intake headroom when the farmer enters a local depth and intake. Tight headroom removes pumping-intensive options. A stale or missing outlook prevents expansion beyond the modeled baseline.

## Cash flow

The crop library provides farm-gate gross revenue and cultivation costs. A local maize offer per tonne changes revenue. Quote the transport basis when recording a buyer offer. An optional incremental pumping cost above the library allowance changes operating cash. Transition expenses apply to newly planted crop hectares, including compatible summer area. Default INR 2,500/new hectare is an illustrative allowance. Replace it with itemized local seed preparation, labour, rental and training costs that are additional to annual cultivation expenses.

Equipment plus switching and residue-transition costs determine capital required. Eligible subsidy is capped at equipment cost. Cash contributed up front reduces financed principal. The monthly amortizing payment uses annual nominal rate divided by twelve. Zero interest divides principal by the number of payments. Each month books EMI, maintenance, other debt and household withdrawals. Harvest receipts follow June–May timing assumptions, with payments delayed when entered. In the absence of a detailed summer calendar, summer proceeds are booked in the final modeled month. A delayed subsidy initially draws on the opening balance. Borrowing costs for a separate subsidy bridge and outstanding crop receivables after the final projection date are excluded.

Annual operating cash, stressed after-debt cash, first-year net cash and minimum balance answer different questions. Starting cash is optional. When present, every month across the selected term must respect the entered reserve. Without it, the UI explicitly leaves seasonal liquidity unverified. Matched yield, price and input-cost shocks are applied to both plans. The farmer's absolute annual cash floor and monthly EMI limit remain independent constraints. The selected term's NPV discounts incremental annual cash changes at 8% with immediate cash contribution at time zero. Payback and ROI use unlevered incremental annual income after equipment maintenance. Price histories, insurance contracts and confirmed buyers would materially improve these estimates.

## Hand checks

- At INR 156,000 equipment cost, INR 15,600 down and zero additional switching cost, financed principal is INR 140,400. Tenure, rate and EMI are tested independently. A zero monthly allowance rejects the loan.
- With no loan, no payment delays and no household withdrawals, first-year net cash equals annual operating cash minus own contribution. The monthly closing balances reconcile to cash flows and opening cash.
- A subsidy delayed six months leaves principal unchanged and reduces first-month cash by the outstanding subsidy. A delayed sale can push real cash out of the first year.
- Raising installed costs, setting an intake at or above the water surface in depth terms, or imposing a minimum liquidity reserve can eliminate a proposal. The current plan should be reviewed when no transition is feasible.

Exact demo inputs and figures are in deck_facts.json. They are examples of a decision under assumptions. They do not establish a return a farmer will receive.
