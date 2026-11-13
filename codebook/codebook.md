# Annotation codebook, v0.2 (2026-10-02)

Each posting is labeled by two annotators working independently. A third person adjudicates disagreements.

**Version history**
- **v0.1:** initial draft.
- **v0.2:** adds decision rules R1–R10 and the `invalid_posting` flag. The rules came from a 100-posting codebook pilot run by an AI assistant (Claude). Those pilot labels are stored as `PILOT_AI_codebook_labels_NOT_GOLD.csv`. They are **not** gold labels and are never used in evaluation. Annotators must not look at that file.

## Fields
| Field | Values |
|---|---|
| `ie_relevance` | `relevant` / `borderline` / `not_relevant` |
| `role_category` | one primary category (below). Use `not_ise` if and only if `not_relevant`. |
| `ie_explicit` | Yes if the text names industrial engineering, systems engineering, management engineering, or IISE (e.g., as an accepted degree) |
| `entry_level` | Yes if open to students, interns, new graduates, or 0–2 years of experience |
| `invalid_posting` | Yes if the page is not a real, live job posting (expired, "not available", empty, or a category page). Label relevance from the title only and tick this box. |
| `notes` | free text. Cite the rule number (e.g., "R2") when a rule decided the case. |

## Core rule
A posting is **relevant** if its *core duties* apply ISE methods to health-system operations or decisions. Methods include process, performance, or quality improvement (Lean, Six Sigma, PDSA); operations, capacity, or flow analysis; scheduling and staffing analysis; optimization and simulation; data analytics, BI, or data science for decision support; quality and performance measurement; supply chain and procurement systems; project or program management of operational change; health-IT and clinical systems analysis (e.g., Epic analysts); workforce and productivity analysis; strategic planning analysis; and management engineering.

**Borderline** means ISE methods are present but secondary, or the setting is outside health-system operations (see the rules).

**Not relevant** covers direct patient care, clinical research coordination, clerical and reception work, food and environmental services, security, transport, the trades, legal counsel, and teaching or faculty roles.

**Read past the boilerplate.** Many postings open with several paragraphs of "About us". The duties usually begin at "Responsibilities", "Essential Functions", "Position Summary", or "A day in the life".

## Decision rules (from the pilot)
| # | Situation | Label |
|---|---|---|
| R1 | Data analyst or data scientist roles **in a research lab or grant-funded study** | `borderline` if the core work is modeling or analytics. `not_relevant` if it is mainly study coordination, recruitment, or data entry. |
| R2 | **Department managers and supervisors** (patient access, front desk, clinical operations) | `relevant` only if analysis, process redesign, or performance measurement is a *core* duty. `borderline` if it is mentioned but secondary. `not_relevant` if the role is purely supervisory or administrative. |
| R3 | **Facilities, capital, or construction** project management | `borderline` (project management outside care-delivery operations) |
| R4 | **Data engineering, data architecture, AI/ML engineering** | `relevant` if the stated purpose is analytics or decision support for operations or care. `borderline` if it is pure infrastructure. |
| R5 | **Quality or performance-improvement roles that require a clinical license** (e.g., RN) | `relevant` if PI, quality measurement, or program evaluation is the core duty. The license requirement does not change the label. |
| R6 | **Revenue-cycle compliance roles** (coding auditor, clinical documentation specialist) | `not_relevant`, unless the role analyzes revenue-cycle *performance* (then `relevant`, financial category) |
| R7 | **Safety and environmental health inspection** with data tracking or CI | `borderline`, `other_ise` |
| R8 | **Clinical support roles** that list QI or capacity projects as a duty | `borderline`. If QI is only an optional "opportunity", `not_relevant`. |
| R9 | **Expired or unavailable posting** | tick `invalid_posting` (excluded from the main analysis) |
| R10 | **Executive or administrative assistants** to analytics or strategy leaders | `not_relevant` (the department doesn't make the role ISE) |

## Role categories
1. Process / performance / quality improvement
2. Operations & capacity analytics (patient flow, scheduling, staffing)
3. Data analytics / BI / data science / decision support
4. Financial & revenue-cycle analytics
5. Supply chain, logistics & procurement systems
6. Project / program management
7. Clinical & health IT systems analysis (Epic, applications, EHR)
8. Strategy & planning
9. Management engineering (explicit)
10. Other ISE (e.g., safety engineering, human factors)
- Not ISE (only with `not_relevant`)

## Process
> **v2 design:** there are no human annotators. This codebook is the labeling instruction for the model panel and the optional author spot-check. The steps below apply only if human annotation is ever added.

1. **Calibration:** both annotators label the same 30 practice postings, which are **not** from the sample (in the app, choose the dataset `practice`). They discuss the disagreements and agree on how to apply the rules. No rule may be changed after the main round starts, except through a logged amendment.
2. **Main round:** both annotators label every posting in the sample independently, in the app. Report Cohen's κ for `ie_relevance` and `role_category`.
3. **Adjudication:** a third person resolves disagreements and records the final labels in `adjudicated.csv`.
