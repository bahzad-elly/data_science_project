# ڕاپۆرتی هەنگاوی ٤: دروستکردن و هەڵبژاردنی فیچەر (Feature Engineering & Selection)

کۆد: `src/step4_features.py` | دەرچوو: `data/shoppers_features.csv`، `data/selected_features.csv`، `data/feature_ranking.csv`، `figures/06_feature_importance.png`

## ١. فیچەرە نوێیەکان (Feature Engineering)
| فیچەر | فۆرمۆل / واتا |
|---|---|
| TotalPages / TotalDuration | کۆی پەیجەکان / کۆی کاتی سەردان |
| AvgTimePerPage | کۆی کات ÷ کۆی پەیجەکان |
| ProductPageShare | ڕێژەی پەیجی بەرهەم لە کۆی پەیجەکان |
| ProductTimeShare | ڕێژەی کاتی بەرهەم لە کۆی کات |
| AvgProductTime | کات بۆ هەر پەیجێکی بەرهەم |
| BounceExitGap | ExitRates − BounceRates |
| HasPageValue | ئایا PageValues > 0 (١/٠) |
| IsReturning / IsNew / NearSpecialDay | ئاماژەی ١/٠ بۆ جۆری سەردانکەر و نزیکی ڕۆژی تایبەت |
| log_* | `log(1+x)` بۆ ماوەکان و PageValues بۆ کەمکردنەوەی کاریگەری دەرپەڕەکان (skew) |
| Season | وەرز لە مانگەوە (زستان، بەهار، هاوین، پاییز) |
| IsNov | مانگی نۆڤەمبەر (بەرزترین مانگی کڕین) |
| TrafficGroup | ٥ جۆری باوی TrafficType، ئەوانی تر کۆکرانەوە لە `T_other` |

## ٢. کۆدکردن (Encoding)
- `Month`, `VisitorType`, `TrafficGroup`, `Season` ← **One-Hot Encoding**.
- `OperatingSystems`, `Browser`, `Region`, `TrafficType` (کۆدی پۆل) لابران، چونکە ژمارەکانیان بڕ نین و One-Hot بۆیان فیچەری زۆر و بێسوود دروست دەکات.
- دوای دروستکردن و کۆدکردن: **٥١ فیچەر**.

## ٣. هەڵبژاردنی فیچەر (Feature Selection)
بۆ ڕێگریی لە **Data Leakage** ، داتا *پێشتر* بە شێوەی stratified بۆ train (٨٠٪) و test (٢٠٪) دابەشکرا (`random_state=42`) و هەموو هەڵبژاردنەکان **تەنها لەسەر train** کران.

1. **لابردنی فیچەری هاوشێوە** (|correlation| > ٠.٩٥): ٨ فیچەر لابران، وەک `TotalPages`، `TotalDuration`، `AvgProductTime`، `IsNew`، `log_TotalDuration`، `Month_Nov` و دوو ستوونی `VisitorType`. ئەمانە زانیاری دووبارەیان هەبوو (multicollinearity).
2. **ڕیزبەندی گرنگی** بە دوو شێوە: **Mutual Information** و **Random Forest importance** (٣٠٠ دار، `class_weight=balanced`). ڕیزبەندی هەردووکیان تێکەڵ کران (نیوە نیوە).
3. **هەڵبژاردن**: ٢٠ فیچەری سەرەوە یان ئەوانەی RF importance ≥ ٠.٠١ ـیان هەیە ← **٢٠ فیچەر** ماوەتەوە.

## ٤. فیچەرە هەڵبژێردراوەکان (بە ڕیزی گرنگی)
`log_PageValues`, `PageValues`, `HasPageValue`, `ExitRates`, `log_ProductRelated_Duration`, `ProductRelated_Duration`, `BounceExitGap`, `ProductRelated`, `BounceRates`, `ProductPageShare`, `AvgTimePerPage`, `ProductTimeShare`, `Administrative_Duration`, `Season_Autumn`, `log_Administrative_Duration`, `Administrative`, `IsNov`, `log_Informational_Duration`, `Season_Spring`, `Informational`.

## ٥. دەرئەنجامەکان
- **PageValues** و وەشانەکانی (`log_`، `HasPageValue`) بە جیاوازییەکی گەورە لە پێشەوەن (RF ≈ ٠.١٧–٠.١٩). ئەمە لەگەڵ دۆزینەوەی هەنگاوی ٣ دەگونجێت (r = ٠.٤٩).
- فیچەرە دروستکراوەکان (`BounceExitGap`، `ProductPageShare`، `AvgTimePerPage`، `ProductTimeShare`) هەموویان ڕیزی ٧ تا ١٢ یان گرتووە، واتە سوودمەند بوون.
- مانگی نۆڤەمبەر و وەرزی پاییز/بەهار کاریگەرییەکی مامناوەندییان هەیە.
- کەمترین گرنگی: `Informational`.

## تێبینی
- فیچەری وەک `PageValues` و `log_PageValues` هاوشێوەن (هەردووک ماونەتەوە چونکە حەدی ٠.٩٥ تێپەڕ نەکرا). مۆدێلە دارستانییەکان کێشەیان نییە، بەڵام بۆ Logistic Regression لەوانەیە یەکێکیان لاببرێت.
- Scaling (StandardScaler) لە هەنگاوی ٦ لەناو Pipeline دەکرێت تا leakage نەبێت.

## هەنگاوی داهاتوو
هەنگاوی ٥: هەڵبژاردن و ڕوونکردنەوەی مۆدێلی پێشنیارکراو.
