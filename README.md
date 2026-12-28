# DICOM Explorer

تطبيق ويندوز خفيف وميسّر مبني بـ **PySide6 (Qt)** يعمل **محلياً بالكامل بدون إنترنت** لاستكشاف جميع أنواع صور الأشعة الطبية (`DICOM`) بلغة بشرية وصفية ومكانية متقدمة عبر **`NumPy` + `SciPy`** والصوت الفوري (`pyttsx3`).

## المميزات الرئيسية
- **يدعم جميع أنواع `DICOM` الصورية** (`CT`, `MRI`, `CR`, `DX`, `MG`, `US`, `PT`, `NM`, `XA`) بما فيها الملفات المضغوطة (`pylibjpeg`)، ويرفض ملفات `DICOM` بدون صورة.
- **وصف الشريحة كاملة (`V`) وعدسة فحص متداخلة (`50%` تداخل):**
  - زر/اختصار **`V`** يبدّل بين **نظرة شاملة على الشريحة كاملة** و**عدسة الفحص الدقيقة**.
  - يعرض **الموقع النسبي بالمليمتر داخل السلسلة** و**اتجاه المريض (`R/L/A/P/H/F`)** داخل **وصف الشريحة كاملة فقط** عند توفّر الوسوم ثلاثية الأبعاد.
  - التنقل بالأسهم (`↑ ↓ ← →`) في 3 أحجام (`G`: نطاق واسع، نطاق متوسط، نطاق دقيق) دون قطع الأجسام عند حدود مربعات ثابتة.
  - تثبيت موضع العدسة عند التنقل بين الشرائح (`Page Up` / `Page Down`) مع قفز سريع **`±10` شرائح** (`Shift + Page Up` / `Shift + Page Down`).
- **علامات مرجعية للشرائح المهمة (`Bookmarks`):** تعليم أو إلغاء تعليم الشريحة الحالية (`B`)، والانتقال السريع للشريحة المعلّمة التالية (`N`) أو السابقة (`Shift+N`).
- **وصف فيزيائي وهندسي متقدم (`NumPy` + `SciPy`):**
  - **`CT`:** فصل **7 فئات نسيجية** (هواء حر، نسيج رئة، دهون، سوائل، أنسجة رخوة، عظم إسفنجي أو صبغة، عظم كثيف) مع تحديد النسيج الغالب من **أكبر نسبة بكسلات فعلية**، وفحص الشقوق الخطية داخل العظم الكثيف.
  - **مقاييس حقيقية بالمليمتر (`mm`)** عند توفّر `PixelSpacing` مع حد أدنى علمي **`≥ 3 مم`** (`~7.07 مم²`) لترشيح الشوشرة، والرجوع للبكسل عند غياب `PixelSpacing`.
  - **تحليل الأجزاء والنقاط الصغيرة:** موقعها، مقاسها، شكلها، اتجاهها، حدة حوافها، حالة قلبها الداخلي، امتدادها خارج النطاق، رصد النقاط الصغيرة عبر `Difference of Gaussians`، وتتبّع الاستمرار عبر الشرائح داخل وصف الموضع نفسه.
  - **أبرز الفروق بين الجانبين بشروط هادئة:** لا يفرض عدداً ثابتاً، ولا يعرض إلا الفروق المستمرة (`≥ 22%` مع استمرار في الشريحة المجاورة).
  - **معالجات مخصّصة:** مقارنة السلاسل في `MRI` (`C`)، مقارنة الثدي المقابل في `MG`، تنعيم ضوضاء السونار في `US`، وإبراز المناطق الأعلى نشاطاً في `PET`/`NM`.
  - **تنبيهات الاستثناءات الفيزيائية:** الصبغة، غياب معايرة `HU`، قيم الكثافة العالية جداً (`> 1500 HU`)، ونسبية الشدة في غير `CT`.
- **وصولية وخصوصية كاملة:** العربية على ويندوز العربي (`RTL`) والإنجليزية لغيره (`LTR`)، مفاتيح `Enter` و`Space` مخصّصة بالكامل لتفعيل الأزرار (`D` لإعادة الوصف، `P` للتشغيل/الإيقاف المؤقت)، وبيانات المريض مخفية افتراضياً (`Alt+P`).

## التشغيل من المصدر (للمطورين)
```bash
python -m pip install -r requirements.txt
python main.py
```

## English
Lightweight, 100% offline **PySide6 (Qt)** desktop app for blind radiologists and clinicians to explore **all image DICOM modalities** (`CT`, `MRI`, `CR`, `DX`, `MG`, `US`, `PT`, `NM`, `XA`), including compressed studies via `pylibjpeg`, using deterministic **`NumPy` + `SciPy`** spatial analysis and natural spoken descriptions (`pyttsx3`). Features a **Whole-Slice Overview toggle (`V`)** with **relative millimeter slice position** and **patient orientation (`R/L/A/P/H/F`)** shown only at whole-slice level when DICOM tags are present, **slice bookmarks** (`B` toggle, `N` next, `Shift+N` previous), an overlapping **Focus Lens** (3 sizes via `G`), fast `±10` slice navigation (`Shift + Page Up/Down`), **7-class CT tissue breakdown** from actual pixel majority, real millimeter measurements via `PixelSpacing` with a **≥ 3 mm** equivalent-diameter noise floor (`~7.07 mm²`), neutral connected-area geometry (shape, borders, core vs rim, linear bone clefts, multi-scale subtle points), per-position multi-slice continuity, calm **strict-filtered side-to-side highlights** (`≥ 22%` with neighboring-slice persistence), modality-specific handling (`MRI`, `MG`, `US`, `PET`/`NM`), and physical exception notes. Rejects non-image DICOM files. Automatically selects Arabic on Arabic Windows and English otherwise, with standard `Enter`/`Space` button activation (`D` re-read, `P` play/pause) and patient details hidden by default (`Alt+P`).
