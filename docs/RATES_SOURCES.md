# Cost-rate sources added 2026-12 (HP PWD PMGSY SOR 2021, yardstick 2021, IRC:SP:72/30/48)

Files read: HP PWD Schedule of Rates 2021 PMGSY Road works and Bridge works; HP PWD yardstick letter PW(R)123 dated 22-01-2021 (2 pages, scanned); IRC:SP:72-2015 (low-volume rural road pavements); IRC:SP:30-2019 (economic evaluation); IRC:SP:48-2023 (Hill Road Manual, 2nd revision).

## What each source settles
| Item | Source | Status |
|---|---|---|
| Pavement design basis | IRC:SP:72-2015 Fig. 4 catalogue. Subgrade CBR 5-6, traffic T6 (3-6 lakh ESAL): 20 mm premix carpet + 75 mm WBM Gr3 + 75 mm WBM base + 125 mm GSB + 100 mm improved subgrade | Sourced. Subgrade CBR and design traffic are still ASSUMED for the route; they must come from a survey or a stated class. |
| Pavement rate | PMGSY SOR 2021 through rates: premix carpet VG-10 Rs165/m2, seal coat type B Rs58, prime coat Rs55, WBM Gr3 (mech) Rs2278/m3, GSB Gr II Rs1664/m3, subgrade Rs310/m3 | Sourced. Rs859/m2, so Rs4.72 M/km at 5.5 m width. The earlier Rs12.58 M/km was an NH-type GSB+WMM+DBM+BC build. |
| Excavation | PMGSY SOR 2021 item 37 (hill road): soil Rs125.53/m3, ordinary rock Rs182, hard rock Rs356 | Sourced |
| Retaining / breast wall rates | PMGSY SOR item 38: masonry 1:5 Rs4891/m3, PCC M10 Rs5565, excavation Rs371, filter Rs1554, backfill Rs1050 | Sourced, so Rs19,994 per running metre for the assumed section |
| Wall section | IRC:SP:48-2023 Annex: RR masonry in 1:6 mortar up to 6 m, top width 0.6 m, front batter 1 in 3 up to 4 m, back face vertical, joints every 9-10 m, no RR masonry walls above 6 m | Partly. Rules sourced; 3.0 m3 per metre kept as ASSUMED (about a 3 m wall). |
| Pipe culvert | PMGSY SOR item 41: NP2 900 mm Rs3341/m, 1000 mm Rs4314/m, 1200 mm Rs6170/m | Sourced rate; length 12 m and headwall volume ASSUMED |
| Slab culvert | PMGSY bridge SOR: RCC M25 Rs7662/m3, RR masonry Rs5187/m3, PCC M15 Rs6200/m3 (open foundation, mixer) | Partly. Steel and shuttering still from HP PWD SOR 2020; dimensions ASSUMED. The bridge SOR superstructure items (solid slab) should replace the proxy. |
| Whole-road cross-check | HP PWD yardstick 01-02-2021, general mountainous (25-60% cross slope), 5/7 m single lane: widening 28.68 + cross drainage 12.41 + GSB 10.27 + WMM 12.35 + premix carpet 10.19 + drain 4.08 + parapet 2.20 + signage/marking 1.07 = Rs 81 lakh/km (Rs8.1 M/km); with BM 50 mm + BC 30 mm instead of premix, about Rs11 M/km | Model real-road cost Rs10.4 M/km (PMGSY set) lies inside this band. Yardstick rates are ceiling rates for preliminary estimates. |
| Terrain classes | Yardstick notes: plain <10%, sub-mountainous 10-25%, general mountainous 25-60% cross slope; hard/tribal separate column | Usable as a terrain-class definition for the cost model |
| Altitude surcharge | PMGSY SOR hill-road preamble: add 7-132% to manpower and 3-30% to machine rates above 2100 m (table by 300 m band) | Sourced. Not applied: the four tiles cover mostly <2100 m; apply for Lahaul/Kinnaur routes. |
| User cost (five unsourced rates) | IRC:SP:30-2019 gives speed-flow equations by terrain (hilly rows SF13-SF18, SF31-SF36, SF49-SF54, SF67-SF72), a value-of-time table (Table 6, Rs/hr, March 2019) and the WPI ratio method to update VOC | Structure only. It has no Rs/km maintenance, closure or grade penalty. cUser could be rebuilt from Table 6 and the hilly speed-flow lines with a traffic count; cGrade, cHard, mAnn, cClose stay unsourced. |

## Result of the re-pricing (a8/a8_cost_pmgsy.py, a2_out_pmgsy)
- Real road: Rs10.4 M/km (PMGSY central), 9.6 soil, 12.4 hard rock, 12.6 with slab culverts; Rs18.2 M/km if the heavy NH-type pavement is kept.
- Router cost / real road: 0.40-0.46 (PMGSY central); order unchanged across presets (Risk-averse lowest, Bypass settlements highest); cheaper than the real road in 11 of 12 pairs (Shortest 12 of 12). Pavement +/-20% moves the ratios by about 0.03.
- Cost shares of the real road change: pavement 46% (was 65%), walls 29% (was 11%), earthwork 17%, drainage 3%. With a light pavement, walls and earthwork matter more, which is where routing can save money.
- A2 lifecycle (data/raw/pwd_rates_pmgsy.json, cBase 4.97, cEarth 4.12; the five unsourced rates kept at their previous absolute values): Lifecycle-optimal NPV vs real road 0.238 (0.284 with the 2020 SOR set); Learned 0.50; Hand-set 0.394; Shortest 1.60; ranking unchanged; repair+closure 11% of lifecycle-optimal cost.

## Caveats
- The yardstick letter, note 7: "rates at 5% may be enhanced for each financial year by taking the base year 2021-22". This conflicts with the "2020-21 equals 2026" check; no escalation was applied. Decide and state one position in the report.
- The PMGSY SOR serves rural roads (single lane); an NH or state highway would use the main SOR and IRC:37, which is the heavier set already in a8_cost_sor.
- Through rates exclude carriage beyond the stated leads; they include contractor profit and overheads.
- Text of the yardstick letter was read from page images; the PMGSY SOR text layer reads cleanly for the quoted rows, but check them against the pages before final use.

---
# Batch 2 (2026-12-04): NH-510 DPR, HP SoR 2025 workbook, PMGSY-III clearance, World Bank HPSRTP, NH-70 EIA, ADB NH-21 report, ATCC RFP, ESIA

## 1. Escalation: the 2025 HP PMGSY SoR workbook contradicts "no escalation"
`Final_Standard_SoR_File_03.2025_0.xlsx` is a PMGSY schedule with "Previously vetted SoR" and "Proposed SoR (Rates 2025)" columns. The previous column matches the HP PMGSY SOR 2021 (mazdoor Rs350/day, mason Rs505.17/421.17, tipper Rs570/h, excavator Rs1080/h, HYSD steel Rs59,875/t), so it is a revision of the same HP schedule. Whether it was approved is not stated in the file ("proposed").
| Item | 2021 (used in model) | 2025 proposed | Change |
|---|---|---|---|
| Mazdoor (unskilled) per day | 350 | 466.67 | +33% |
| Hydraulic excavator 0.9 m3 per hour | 1080 | 2782 | +158% |
| Tipper per hour | 570 | 684 | +20% |
| HYSD steel per tonne | 59,875 | 63,700 | +6% |
| Hill-road excavation, soil, mech (Rs/m3) | 125.53 | 179.78 | +43% |
| Hill-road excavation, ordinary rock, mech | 182 | 310.33 | +71% |
| Hill-road excavation, hard rock | 356 | 471.74 | +33% |
| GSB Grading II (Rs/m3) | 1664 | 2147.12 | +29% |
| Premix carpet 20 mm, emulsion (Rs/m2) | 188 | 197.02 | +5% |
| Prime coat (Rs/m2) | 55 | 55.29 | +1% |
Changes are uneven: earthwork items rose most, surfacing least. The HP PWD yardstick letter also says "rates at 5% may be enhanced each financial year from base year 2021-22". Both disagree with the claim that 2020-21 equals 2026, at least for PMGSY items. The HP PWD main SOR 2020 was not re-checked here.
Model effect (a8_cost_pmgsy.py, "PMGSY 2025-proposed items"; only the identified items replaced, all others stay at 2021): real road Rs10.8 M/km (soil), 12.4 (ordinary rock), 14.2 (hard rock); router/real ratio 0.39-0.47 (was 0.39-0.46); order unchanged; earthwork share of the real road rises from 17% to 25%. Uniform escalation would not change any ratio; only the uneven part matters.

## 2. Real HP costs per km by road class (benchmarks, not model inputs)
| Road class | Source | Cost per km |
|---|---|---|
| PMGSY-III up-gradation (3.0 to 3.75 m carriageway), 254 works, 2,682.9 km, Rs2,643 Cr | MoRD clearance 16-08-2023 (scanned letter, read from the image) | Rs 98.5 lakh |
| Model real road, PMGSY set, single lane | a8_cost_pmgsy.py | Rs 10.4 M (1.04 Cr) |
| MDR up-gradation to intermediate/double lane (Baddi-Sai 34 km, Dadhol-Ladraur 13.5 km, Mandi-Rewalsar-Kalkhar 28 km, Raghunathpura-Mandi 2.7 km) | World Bank PAD3462, Table 1, total economic cost | Rs 4.94, 4.54, 5.0, 2.86 Cr |
| NH-70 Hamirpur-Mandi, 2-lane with paved shoulders | EIA, Section 2.13 | Rs 10.15 Cr |
| NH-21 Kiratpur-Ner Chowk 4-lane DBFOT, Rs2,291 Cr, 84.38 km | ADB/IIFCL report | about Rs 27 Cr |
| NH-510 Sikkim km 32.5-33.6, civil cost excluding the tunnel, junction and dumping yard (Rs69.2 M over 1.1 km) | NHIDCL DPR vol. IV (Jun 2020) | about Rs 6.3 Cr |
The PMGSY rate set represents a single-lane rural road. A state or national highway costs 4 to 25 times as much per km, so absolute rupees depend on the road class chosen. The ratio of router cost to real-road cost is the quantity the study should report.
Wall unit costs in the NH-510 DPR: 4 m retaining wall Rs41,663/Rm, 6 m Rs67,511/Rm, 2 m breast wall Rs13,742/Rm, 3 m Rs24,294/Rm. The model wall (3 m3/Rm, Rs19,994/Rm) falls between the 2 m and 3 m breast walls. DPR pavement: Rs18.1 M/km; formation Rs218/m3 at about 32,600 m3/km.

## 3. Maintenance rate (mAnn) now has a bracket
- NHIDCL DPR rule: maintenance for 10 years = 0.25% of civil cost per year for 5 years, then 0.5%. On Rs10.4 M/km that is Rs0.026-0.052 M/km/yr.
- World Bank PAD footnote 11 (HPPWD, 2016-17): direct labour about US$22,000 per lane-km/yr; performance contracts about US$8,200 per lane-km/yr. At Rs67/US$ that is Rs1.47 M and Rs0.55 M. The project target is US$10,000. This spending covers emergency work and landslide clearance, so it overlaps the model's hazard-repair term.
- Model placeholder: Rs0.257 M/km/yr.
Sensitivity (a2_out_mann_lo / a2_out_mann_hi): Lifecycle-optimal NPV vs real road 0.219 (mAnn 0.052), 0.238 (0.257), 0.260 (0.55). Learned 0.496 / 0.500 / 0.507. Ranking unchanged. The result does not depend on which value is chosen. The base value stays 0.257 until a rule is picked; the report should show the 0.05-0.55 range.

## 4. Traffic and other files
- NH-70 EIA Table 2.12 (projected AADT, PCU, four sections, 2024): 10,619 / 8,011 / 757 / 11,146. ADB NH-21 Table 1.19: 15,068-20,070 PCU in 2011. These are national-highway volumes, far above a rural road, so they cannot set cUser for an unbuilt road. A traffic class would have to be assumed from SP:72 (T1-T9) or the road's catchment.
- ATCC RFP (IHMCL, Oct 2017): a tender for counters on HP national highways. It has no traffic counts.
- ESIA (HPSRTP) and the NH-70/NH-21 EIAs: safeguard documents. They give no unit costs beyond the figures above; the HPSRTP PAD notes landslide-prone sections and bioengineering measures.
- PMGSY SoR 2025 workbook chapter 15 (Maintenance of Roads) has rate analyses for pothole repair, rain-cut restoration and shoulder repair, which can build a routine maintenance estimate per km if quantities per km are chosen.

---
# Base case now (2026-12-04): 2025 items, single-lane rural class, no experts for weights
- **Escalation decision:** the base case uses the HP PMGSY SoR 2025 (proposed) rates for the items identified one-to-one (hill-road excavation, GSB Gr II, premix carpet, prime coat) and 2021 rates for all other items. Rates file: `data/raw/pwd_rates_base.json` (cBase Rs5.59 M, cEarth Rs7.03 M per earthwork-index unit; pavement Rs5.23 M/km at 5.5 m). The 2021 file (`pwd_rates_pmgsy.json`) remains as the comparison.
- **Road class decision:** single-lane rural road (PMGSY standard) is the base class. Reason: it is the class a new road A to B in HP is most likely to be (PMGSY-III averages Rs98.5 lakh/km against Rs10.4-12.4 M/km modelled), and its SOR, pavement catalogue (SP:72) and wall rules (SP:48) are all in hand. The NH-510 reference set (real road Rs32.6 M/km) is kept as the heavier-class case. Report the ratio of router cost to real-road cost, which is stable across classes (0.39-0.47 rural, 0.56-0.70 NH-type).
- **A2 lifecycle, base case** (`a2_out_base`): Lifecycle-optimal NPV vs real road 0.245 +/- 0.015; Learned 0.500; Hand-set 0.395; Shortest 1.58; repair + closure 10.7% of the lifecycle-optimal cost; ranking unchanged against every earlier rate set.
- **Weights without experts** (`a6/a6_weights_free.py`, `a6/results/weights_free.csv`): over 5,000 weight vectors drawn uniformly, the most-robust front route wins a mean 25% of weight space (19-43% by pair), and 4-8 routes per pair each win more than 5%. Only one of six pairs (pair 4, 43%) has a clearly robust route. CRITIC weights computed from the fronts are near-equal (0.24, 0.26, 0.23, 0.27 for cost, risk, environment, access). Equal weights pick the most-robust route in 3 of 6 pairs; the knee point in 1 of 6. Reading: without stakeholder input the weights, not the data, decide the recommendation in most pairs. The report should present the Pareto front and this weight-space share, and label the five stakeholder profiles as illustrative placeholders.
