# Data Audit Report

## Dataset

- Training shape: 1460 rows x 81 columns.
- Test shape: 1459 rows x 80 columns.
- The target is `SalePrice`; `Id` is an identifier and excluded from predictors.
- Source dictionary: `data/raw/data_description.txt`.

## Feature dictionary

`pandas_dtype` is the CSV-imported storage type; `semantic_type` is the analysis role. Missing percentages use all 1460 labeled training rows as the denominator. A column with no observed missing values is not evidence that future inputs cannot be missing.

| feature | pandas_dtype | semantic_type | missing_count | missing_percent | missing_meaning |
| --- | --- | --- | --- | --- | --- |
| Id | int64 | Identifier | 0 | 0.0 | No missing values observed |
| MSSubClass | int64 | Nominal categorical | 0 | 0.0 | No missing values observed |
| MSZoning | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| LotFrontage | float64 | Numeric measure/count/year | 259 | 17.74 | Unknown/unrecorded; impute from the training fold |
| LotArea | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| Street | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Alley | str | Nominal categorical | 1369 | 93.77 | None (no alley access) |
| LotShape | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| LandContour | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Utilities | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| LotConfig | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| LandSlope | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| Neighborhood | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Condition1 | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Condition2 | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| BldgType | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| HouseStyle | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| OverallQual | int64 | Ordinal categorical | 0 | 0.0 | No missing values observed |
| OverallCond | int64 | Ordinal categorical | 0 | 0.0 | No missing values observed |
| YearBuilt | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| YearRemodAdd | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| RoofStyle | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| RoofMatl | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Exterior1st | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Exterior2nd | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| MasVnrType | str | Nominal categorical | 872 | 59.73 | Mixed: zero veneer area means none; positive or missing area leaves type unknown |
| MasVnrArea | float64 | Numeric measure/count/year | 8 | 0.55 | Unknown/unrecorded; impute from the training fold |
| ExterQual | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| ExterCond | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| Foundation | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| BsmtQual | str | Ordinal categorical | 37 | 2.53 | None (no basement) |
| BsmtCond | str | Ordinal categorical | 37 | 2.53 | None (no basement) |
| BsmtExposure | str | Ordinal categorical | 38 | 2.6 | Mixed: 37 rows have no basement; one basement row has unknown exposure |
| BsmtFinType1 | str | Ordinal categorical | 37 | 2.53 | None (no basement) |
| BsmtFinSF1 | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BsmtFinType2 | str | Ordinal categorical | 38 | 2.6 | Mixed: 37 rows have no basement; one basement row has unknown type |
| BsmtFinSF2 | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BsmtUnfSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| TotalBsmtSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| Heating | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| HeatingQC | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| CentralAir | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| Electrical | str | Nominal categorical | 1 | 0.07 | Unknown/unrecorded; impute from the training fold |
| 1stFlrSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| 2ndFlrSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| LowQualFinSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| GrLivArea | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BsmtFullBath | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BsmtHalfBath | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| FullBath | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| HalfBath | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BedroomAbvGr | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| KitchenAbvGr | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| KitchenQual | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| TotRmsAbvGrd | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| Functional | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| Fireplaces | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| FireplaceQu | str | Ordinal categorical | 690 | 47.26 | None (no fireplace) |
| GarageType | str | Nominal categorical | 81 | 5.55 | None (no garage) |
| GarageYrBlt | float64 | Numeric measure/count/year | 81 | 5.55 | None (no garage; missing rows have no GarageType) |
| GarageFinish | str | Ordinal categorical | 81 | 5.55 | None (no garage) |
| GarageCars | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| GarageArea | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| GarageQual | str | Ordinal categorical | 81 | 5.55 | None (no garage) |
| GarageCond | str | Ordinal categorical | 81 | 5.55 | None (no garage) |
| PavedDrive | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| WoodDeckSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| OpenPorchSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| EnclosedPorch | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| 3SsnPorch | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| ScreenPorch | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| PoolArea | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| PoolQC | str | Ordinal categorical | 1453 | 99.52 | None (no pool) |
| Fence | str | Nominal categorical | 1179 | 80.75 | None (no fence) |
| MiscFeature | str | Nominal categorical | 1406 | 96.3 | None (no miscellaneous feature) |
| MiscVal | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| MoSold | int64 | Nominal categorical | 0 | 0.0 | No missing values observed |
| YrSold | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| SaleType | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| SaleCondition | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| SalePrice | int64 | Target (numeric) | 0 | 0.0 | No missing values observed |

## Missingness review

The source data show why a single blanket `None` rule would be unsafe. For `MasVnrType`, 859 missing rows have zero veneer area, 5 have positive area, and 8 have missing area; only zero area is treated as no veneer. `MasVnrArea` itself is unknown when missing and is median-imputed. For `BsmtExposure` and `BsmtFinType2`, 37 missing rows have no basement, while one row in each field has a basement and an unknown category. The pipeline maps the former to `None` and imputes the latter from the training-fold mode. The 81 missing `GarageYrBlt` values match missing `GarageType`, with zero garage cars and area, so they mean no garage. `LotFrontage` and the single missing `Electrical` value are unknown/unrecorded. See `feature_data_dictionary.csv` for every field's observed missing count, percentage, and classification.

## Outlier investigation

The notebook flags records above 4,000 square feet of above-grade living area for review. The threshold is a transparent screening choice, not a fitted cutoff.

| Id | GrLivArea | SalePrice | review_note |
| --- | --- | --- | --- |
| 692 | 4316 | 755000 | Large area / high sale price: review; retain |
| 1183 | 4476 | 745000 | Large area / high sale price: review; retain |
| 524 | 4676 | 184750 | Large area / comparatively low sale price: investigate; retain |
| 1299 | 5642 | 160000 | Large area / comparatively low sale price: investigate; retain |

**Decision:** retain the flagged observations in the source/training data. The two large-area, lower-price sales merit a sensitivity check in later model evaluation, but the supplied files do not prove they are erroneous. Do not remove rows solely to improve validation scores, and do not use test-set outcomes to decide exclusions.

## Feature-by-feature encoding decisions

Meanings and documented labels are taken from the supplied Ames `data_description.txt`; observed labels are the non-missing values in `train.csv`. The two category lists are shown separately because the dictionary and Kaggle CSV sometimes use different labels, and some documented levels do not occur in the training split. `NA` in the source dictionary denotes an absent feature; the preprocessing code represents structural absence as `None`. The ordinal order column matches the pipeline configuration. `OverallQual` and `OverallCond` already contain ordered numeric ratings, so their pipeline branch scales the numeric values instead of applying `OrdinalEncoder`.

| Feature | Meaning (Ames data description) | Categories listed in data_description.txt | Observed in train.csv | Meaningful natural order? | Selected encoding | Exact ordinal order | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Alley | Type of alley access to property | Grvl; Pave; NA | Grvl; Pave; None (pipeline structural-absence category) | No | One-Hot | Not applicable; no order imposed | The dictionary describes gravel or paved alley access, not an ordered quality scale; assigning rank would assume paved access is universally better. |
| BldgType | Type of dwelling | 1Fam; 2FmCon; Duplx; TwnhsE; TwnhsI | 1Fam; 2fmCon; Duplex; Twnhs; TwnhsE | No | One-Hot | Not applicable; no order imposed | These are distinct dwelling forms, not levels of size, quality, or value. |
| BsmtCond | Evaluates the general condition of the basement | Ex; Gd; TA; Fa; Po; NA | Fa; Gd; Po; TA; None (pipeline structural-absence category) | Yes | Ordinal | None < Po < Fa < TA < Gd < Ex | Basement condition is explicitly rated from poor to excellent; no basement is below the present-condition levels. |
| BsmtExposure | Refers to walkout or garden level walls | Gd; Av; Mn; No; NA | Av; Gd; Mn; No; None (pipeline structural-absence category) | Yes | Ordinal | None < No < Mn < Av < Gd | The dictionary describes exposure intensity from none/no exposure through average to good exposure. |
| BsmtFinType1 | Rating of basement finished area | GLQ; ALQ; BLQ; Rec; LwQ; Unf; NA | ALQ; BLQ; GLQ; LwQ; Rec; Unf; None (pipeline structural-absence category) | Yes | Ordinal | None < Unf < LwQ < Rec < BLQ < ALQ < GLQ | The Ames dictionary calls this a rating and lists levels from GLQ through Unf. The pipeline reverses that documented best-to-worst listing into low-to-high order, with structural None below Unf. |
| BsmtFinType2 | Rating of basement finished area (if multiple types) | GLQ; ALQ; BLQ; Rec; LwQ; Unf; NA | ALQ; BLQ; GLQ; LwQ; Rec; Unf; None (pipeline structural-absence category) | Yes | Ordinal | None < Unf < LwQ < Rec < BLQ < ALQ < GLQ | The Ames dictionary calls this a rating and lists levels from GLQ through Unf. The pipeline reverses that documented best-to-worst listing into low-to-high order, with structural None below Unf. |
| BsmtQual | Evaluates the height of the basement | Ex; Gd; TA; Fa; Po; NA | Ex; Fa; Gd; TA; None (pipeline structural-absence category) | Yes | Ordinal | None < Po < Fa < TA < Gd < Ex | Basement height/quality levels run from poor to excellent; no basement is the absence level below them. |
| CentralAir | Central air conditioning | N; Y | N; Y | Yes | Ordinal | N < Y | The documented yes/no values form a binary order. |
| Condition1 | Proximity to various conditions | Artery; Feedr; Norm; RRNn; RRAn; PosN; PosA; RRNe; RRAe | Artery; Feedr; Norm; PosA; PosN; RRAe; RRAn; RRNe; RRNn | No | One-Hot | Not applicable; no order imposed | The values name different nearby conditions and directions; proximity types have no shared rank. |
| Condition2 | Proximity to various conditions (if more than one is present) | Artery; Feedr; Norm; RRNn; RRAn; PosN; PosA; RRNe; RRAe | Artery; Feedr; Norm; PosA; PosN; RRAe; RRAn; RRNn | No | One-Hot | Not applicable; no order imposed | The values name different additional nearby conditions and directions; proximity types have no shared rank. |
| Electrical | Electrical system | SBrkr; FuseA; FuseF; FuseP; Mix | FuseA; FuseF; FuseP; Mix; SBrkr | No | One-Hot | Not applicable; no order imposed | The codes describe electrical-system types; some carry condition notes, but the categories do not share a complete documented rating scale. |
| ExterCond | Evaluates the present condition of the material on the exterior | Ex; Gd; TA; Fa; Po | Ex; Fa; Gd; Po; TA | Yes | Ordinal | Po < Fa < TA < Gd < Ex | Exterior-material condition is explicitly rated from poor to excellent. |
| ExterQual | Evaluates the quality of the material on the exterior | Ex; Gd; TA; Fa; Po | Ex; Fa; Gd; TA | Yes | Ordinal | Po < Fa < TA < Gd < Ex | Exterior-material quality is explicitly rated from poor to excellent. |
| Exterior1st | Exterior covering on house | AsbShng; AsphShn; BrkComm; BrkFace; CBlock; CemntBd; HdBoard; ImStucc; MetalSd; Other; Plywood; PreCast; Stone; Stucco; VinylSd; Wd Sdng; WdShing | AsbShng; AsphShn; BrkComm; BrkFace; CBlock; CemntBd; HdBoard; ImStucc; MetalSd; Plywood; Stone; Stucco; VinylSd; Wd Sdng; WdShing | No | One-Hot | Not applicable; no order imposed | Exterior-covering materials are alternatives, not ordered quality levels. |
| Exterior2nd | Exterior covering on house (if more than one material) | AsbShng; AsphShn; BrkComm; BrkFace; CBlock; CemntBd; HdBoard; ImStucc; MetalSd; Other; Plywood; PreCast; Stone; Stucco; VinylSd; Wd Sdng; WdShing | AsbShng; AsphShn; Brk Cmn; BrkFace; CBlock; CmentBd; HdBoard; ImStucc; MetalSd; Other; Plywood; Stone; Stucco; VinylSd; Wd Sdng; Wd Shng | No | One-Hot | Not applicable; no order imposed | Secondary exterior-covering materials are alternatives, not ordered quality levels. |
| Fence | Fence quality | GdPrv; MnPrv; GdWo; MnWw; NA | GdPrv; GdWo; MnPrv; MnWw; None (pipeline structural-absence category) | No | One-Hot | Not applicable; no order imposed | The labels combine privacy levels and fence materials, so they do not define one unambiguous ranking. |
| FireplaceQu | Fireplace quality | Ex; Gd; TA; Fa; Po; NA | Ex; Fa; Gd; Po; TA; None (pipeline structural-absence category) | Yes | Ordinal | None < Po < Fa < TA < Gd < Ex | Fireplace quality is rated from poor to excellent; no fireplace is the absence level below them. |
| Foundation | Type of foundation | BrkTil; CBlock; PConc; Slab; Stone; Wood | BrkTil; CBlock; PConc; Slab; Stone; Wood | No | One-Hot | Not applicable; no order imposed | Foundation methods/materials are distinct types, not ranked levels. |
| Functional | Home functionality (Assume typical unless deductions are warranted) | Typ; Min1; Min2; Mod; Maj1; Maj2; Sev; Sal | Maj1; Maj2; Min1; Min2; Mod; Sev; Typ | Yes | Ordinal | Sal < Sev < Maj2 < Maj1 < Mod < Min2 < Min1 < Typ | The documented deductions form an ordered scale from salvage-only/severe impairment to typical functionality. |
| GarageCond | Garage condition | Ex; Gd; TA; Fa; Po; NA | Ex; Fa; Gd; Po; TA; None (pipeline structural-absence category) | Yes | Ordinal | None < Po < Fa < TA < Gd < Ex | Garage condition is explicitly rated from poor to excellent; no garage is the absence level below them. |
| GarageFinish | Interior finish of the garage | Fin; RFn; Unf; NA | Fin; RFn; Unf; None (pipeline structural-absence category) | Yes | Ordinal | None < Unf < RFn < Fin | Garage interior finish has a natural progression from absent to unfinished, rough-finished, and finished. |
| GarageQual | Garage quality | Ex; Gd; TA; Fa; Po; NA | Ex; Fa; Gd; Po; TA; None (pipeline structural-absence category) | Yes | Ordinal | None < Po < Fa < TA < Gd < Ex | Garage quality is explicitly rated from poor to excellent; no garage is the absence level below them. |
| GarageType | Garage location | 2Types; Attchd; Basment; BuiltIn; CarPort; Detchd; NA | 2Types; Attchd; Basment; BuiltIn; CarPort; Detchd; None (pipeline structural-absence category) | No | One-Hot | Not applicable; no order imposed | The values identify garage locations/configurations, not ordered quality levels. |
| Heating | Type of heating | Floor; GasA; GasW; Grav; OthW; Wall | Floor; GasA; GasW; Grav; OthW; Wall | No | One-Hot | Not applicable; no order imposed | Heating-system types are alternatives with no documented quality order. |
| HeatingQC | Heating quality and condition | Ex; Gd; TA; Fa; Po | Ex; Fa; Gd; Po; TA | Yes | Ordinal | Po < Fa < TA < Gd < Ex | Heating quality/condition is explicitly rated from poor to excellent. |
| HouseStyle | Style of dwelling | 1Story; 1.5Fin; 1.5Unf; 2Story; 2.5Fin; 2.5Unf; SFoyer; SLvl | 1.5Fin; 1.5Unf; 1Story; 2.5Fin; 2.5Unf; 2Story; SFoyer; SLvl | No | One-Hot | Not applicable; no order imposed | The values describe architectural/story configurations; story count and finish status do not form one consistent quality ranking. |
| KitchenQual | Kitchen quality | Ex; Gd; TA; Fa; Po | Ex; Fa; Gd; TA | Yes | Ordinal | Po < Fa < TA < Gd < Ex | Kitchen quality is explicitly rated from poor to excellent. |
| LandContour | Flatness of the property | Lvl; Bnk; HLS; Low | Bnk; HLS; Low; Lvl | No | One-Hot | Not applicable; no order imposed | The values describe different landforms (level, banked, hillside, depression), not one unambiguous increasing scale. |
| LandSlope | Slope of property | Gtl; Mod; Sev | Gtl; Mod; Sev | Yes | Ordinal | Gtl < Mod < Sev | Slope severity has a natural progression from gentle to moderate to severe. |
| LotConfig | Lot configuration | Inside; Corner; CulDSac; FR2; FR3 | Corner; CulDSac; FR2; FR3; Inside | No | One-Hot | Not applicable; no order imposed | The values identify parcel layouts and frontage configurations, not ranked levels. |
| LotShape | General shape of property | Reg; IR1; IR2; IR3 | IR1; IR2; IR3; Reg | Yes | Ordinal | Reg < IR1 < IR2 < IR3 | The documented shape levels progress from regular to increasingly irregular. |
| MSSubClass | Identifies the type of dwelling involved in the sale. | 20; 30; 40; 45; 50; 60; 70; 75; 80; 85; 90; 120; 150; 160; 180; 190 | 20; 30; 40; 45; 50; 60; 70; 75; 80; 85; 90; 120; 160; 180; 190 | No | One-Hot | Not applicable; no order imposed | These integers are dwelling-class labels; the numbers encode categories, not an ordered magnitude. |
| MSZoning | Identifies the general zoning classification of the sale. | A; C; FV; I; RH; RL; RP; RM | C (all); FV; RH; RL; RM | No | One-Hot | Not applicable; no order imposed | Zoning classes are legal/use classifications, not ranked levels. |
| MasVnrType | Masonry veneer type | BrkCmn; BrkFace; CBlock; None; Stone | BrkCmn; BrkFace; Stone; None (pipeline structural-absence category) | No | One-Hot | Not applicable; no order imposed | The values identify veneer materials/types; the type labels do not imply a natural quality rank. Structural absence is represented separately as None. |
| MiscFeature | Miscellaneous feature not covered in other categories | Elev; Gar2; Othr; Shed; TenC; NA | Gar2; Othr; Shed; TenC; None (pipeline structural-absence category) | No | One-Hot | Not applicable; no order imposed | The values identify different miscellaneous feature types, not ordered levels. |
| MoSold | Month Sold (MM) | Not enumerated in data_description.txt | 1; 2; 3; 4; 5; 6; 7; 8; 9; 10; 11; 12 | Cyclic, not linear | One-Hot | Not applicable; no order imposed | Month numbers are cyclic (December and January are adjacent); One-Hot avoids imposing a misleading linear distance. |
| Neighborhood | Physical locations within Ames city limits | Blmngtn; Blueste; BrDale; BrkSide; ClearCr; CollgCr; Crawfor; Edwards; Gilbert; IDOTRR; MeadowV; Mitchel; Names; NoRidge; NPkVill; NridgHt; NWAmes; OldTown; SWISU; Sawyer; SawyerW; Somerst; StoneBr; Timber; Veenker | Blmngtn; Blueste; BrDale; BrkSide; ClearCr; CollgCr; Crawfor; Edwards; Gilbert; IDOTRR; MeadowV; Mitchel; NAmes; NPkVill; NWAmes; NoRidge; NridgHt; OldTown; SWISU; Sawyer; SawyerW; Somerst; StoneBr; Timber; Veenker | No | One-Hot | Not applicable; no order imposed | Neighborhood names identify locations; they have no intrinsic ordinal ranking. |
| OverallCond | Rates the overall condition of the house | 10; 9; 8; 7; 6; 5; 4; 3; 2; 1 | 1; 2; 3; 4; 5; 6; 7; 8; 9 | Yes | Ordinal (native numeric) | 1 < 2 < 3 < 4 < 5 < 6 < 7 < 8 < 9 < 10 | The data dictionary defines a numeric 1–10 condition rating from very poor to very excellent; the existing numeric order is retained. |
| OverallQual | Rates the overall material and finish of the house | 10; 9; 8; 7; 6; 5; 4; 3; 2; 1 | 1; 2; 3; 4; 5; 6; 7; 8; 9; 10 | Yes | Ordinal (native numeric) | 1 < 2 < 3 < 4 < 5 < 6 < 7 < 8 < 9 < 10 | The data dictionary defines a numeric 1–10 material/finish rating from very poor to very excellent; the existing numeric order is retained. |
| PavedDrive | Paved driveway | Y; P; N | N; P; Y | Yes | Ordinal | N < P < Y | Driveway paving has a natural progression from dirt/gravel to partial pavement to paved. |
| PoolQC | Pool quality | Ex; Gd; TA; Fa; NA | Ex; Fa; Gd; None (pipeline structural-absence category) | Yes | Ordinal | None < Fa < TA < Gd < Ex | Pool quality is explicitly rated from fair to excellent; no pool is the absence level below them. |
| RoofMatl | Roof material | ClyTile; CompShg; Membran; Metal; Roll; Tar&Grv; WdShake; WdShngl | ClyTile; CompShg; Membran; Metal; Roll; Tar&Grv; WdShake; WdShngl | No | One-Hot | Not applicable; no order imposed | Roofing materials are distinct alternatives with no documented quality order. |
| RoofStyle | Type of roof | Flat; Gable; Gambrel; Hip; Mansard; Shed | Flat; Gable; Gambrel; Hip; Mansard; Shed | No | One-Hot | Not applicable; no order imposed | Roof shapes are distinct styles, not ranked levels. |
| SaleCondition | Condition of sale | Normal; Abnorml; AdjLand; Alloca; Family; Partial | Abnorml; AdjLand; Alloca; Family; Normal; Partial | No | One-Hot | Not applicable; no order imposed | The values describe different transaction circumstances, not a better-to-worse scale. |
| SaleType | Type of sale | WD; CWD; VWD; New; COD; Con; ConLw; ConLI; ConLD; Oth | COD; CWD; Con; ConLD; ConLI; ConLw; New; Oth; WD | No | One-Hot | Not applicable; no order imposed | The values describe transaction mechanisms/terms, not ranked levels. |
| Street | Type of road access to property | Grvl; Pave | Grvl; Pave | No | One-Hot | Not applicable; no order imposed | Gravel and paved are access-surface types; the source does not define them as levels on a universal value scale. |
| Utilities | Type of utilities available | AllPub; NoSewr; NoSeWa; ELO | AllPub; NoSeWa | Yes | Ordinal | ELO < NoSeWa < NoSewr < AllPub | The documented categories progress from electricity only through added public services to all public utilities. |

## Pipeline choices

- **Numeric unknowns:** median imputation fitted on the training partition.
- **Known numeric structural absences:** zero imputation for `GarageYrBlt` (no garage). Missing `MasVnrArea` is not assumed to be zero and uses the training-fold median.
- **Ordered categories:** explicit, documented level order with `OrdinalEncoder`; known absent-feature levels are `None` and rank below a present feature. Unexpected validation categories map to `-1`.
- **Nominal categories:** `OneHotEncoder(handle_unknown="ignore")`; no arbitrary order is imposed. Structural absences become a `None` level. Other missing categories use the training-fold mode.
- **Skew correction and scaling:** Yeo-Johnson `PowerTransformer` followed by `StandardScaler` for numeric measures/counts; quality/condition ordinals are scaled without skew correction. Both transformations learn parameters only in `fit`.
- **Conditional absence:** `MasVnrType`, `BsmtExposure`, and `BsmtFinType2` use related area fields to distinguish no feature from unknown category; unknown values use a training-fold mode.
- **Leakage safeguard:** keep all preprocessing inside the estimator passed to cross-validation. `modules/module_01_data_audit/tests/test_no_leakage.py` checks that the actual preprocessor sees only each training fold's row indices.

No regression model is trained and no predictions or model-performance results are reported here.
