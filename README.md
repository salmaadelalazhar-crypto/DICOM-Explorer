# DICOM Explorer

تطبيق ويندوز خفيف وميسّر مبني بـ **PySide6 (Qt)** يعمل **محلياً بالكامل بدون إنترنت** لاستكشاف جميع أنواع صور الأشعة الطبية (`DICOM`) بلغة بشرية وصفية ومكانية متقدمة عبر **`NumPy` + `SciPy`** والصوت الفوري (`pyttsx3`).

## المميزات الرئيسية
- **يدعم جميع أنواع `DICOM` الصورية** (`CT`, `MRI`, `CR`, `DX`, `MG`, `US`, `PT`, `NM`, `XA`) ويرفض ملفات `DICOM` بدون صورة.
- **عدسة فحص متداخلة (`50%` تداخل):** التنقل بالأسهم (`↑ ↓ ← →`) في 3 أحجام (`G`: نطاق واسع، نطاق متوسط، نطاق دقيق) دون قطع الأجسام عند حدود مربعات ثابتة، مع تثبيت موضع العدسة عند التنقل بين الشرائح (`Page Up` / `Page Down`).
- **وصف فيزيائي وهندسي متقدم (`NumPy` + `SciPy`):**
  - **`CT`:** فصل **7 فئات نسيجية** (هواء حر، نسيج رئة، دهون، سوائل، أنسجة رخوة، عظم إسفنجي أو صبغة، عظم كثيف) مع تحديد النسيج الغالب من **أكبر نسبة بكسلات فعلية**، وفحص الشقوق الخطية داخل العظم الكثيف.
  - **مقاييس حقيقية بالمليمتر (`mm`)** عند توفّر `PixelSpacing`، مع الرجوع للبكسل عند غيابه.
  - **تحليل التجمّعات والبؤر:** موقعها، مقاسها، شكلها، اتجاهها، حدة حوافها، حالة قلبها الداخلي، امتدادها خارج النطاق، رصد البؤر الصغيرة عبر `Difference of Gaussians`، وتتبّع الاستمرار عبر الشرائح داخل وصف الموضع نفسه.
  - **معالجات مخصّصة:** مقارنة السلاسل في `MRI` (`C`)، مقارنة الثدي المقابل في `MG`، تنعيم ضوضاء السونار في `US`، وإبراز بؤر النشاط في `PET`/`NM`.
  - **تنبيهات الاستثناءات الفيزيائية:** الصبغة، غياب معايرة `HU`، قيم الكثافة العالية جداً (`> 1500 HU`)، ونسبية الشدة في غير `CT`.
- **وصولية وخصوصية كاملة:** العربية على ويندوز العربي (`RTL`) والإنجليزية لغيره (`LTR`)، مفاتيح `Enter` و`Space` مخصّصة بالكامل لتفعيل الأزرار (`D` لإعادة الوصف، `P` للتشغيل/الإيقاف المؤقت)، وبيانات المريض مخفية افتراضياً (`Alt+P`).

## التشغيل من المصدر (للمطورين)
```bash
python -m pip install -r requirements.txt
python main.py
```

## English
Lightweight, 100% offline **PySide6 (Qt)** desktop app for blind radiologists and clinicians to explore **all image DICOM modalities** (`CT`, `MRI`, `CR`, `DX`, `MG`, `US`, `PT`, `NM`, `XA`) using deterministic **`NumPy` + `SciPy`** spatial analysis and natural spoken descriptions (`pyttsx3`). Features an overlapping **Focus Lens** (3 sizes via `G`), **7-class CT tissue breakdown** from actual pixel majority, real millimeter measurements via `PixelSpacing`, connected-cluster geometry (shape, borders, core vs rim, linear bone clefts, multi-scale subtle foci), per-position multi-slice continuity, modality-specific handling (`MRI`, `MG`, `US`, `PET`/`NM`), and physical exception notes. Rejects non-image DICOM files. Automatically selects Arabic on Arabic Windows and English otherwise, with standard `Enter`/`Space` button activation (`D` re-read, `P` play/pause) and patient details hidden by default (`Alt+P`).
