# DICOM Explorer

تطبيق ويندوز خفيف وميسّر مبني بـ **PySide6 (Qt)** يعمل **محلياً بالكامل بدون إنترنت** لاستكشاف جميع أنواع صور الأشعة الطبية (`DICOM`) بالوصف المكاني المفصّل والصوت الفوري (`pyttsx3`).

## المميزات الرئيسية
- **يدعم جميع أنواع `DICOM` الصورية** (`CT`, `MRI`, `CR`, `DX`, `MG`, `US`, `PT`, `NM`, `XA`) ويرفض ملفات `DICOM` بدون صورة.
- **تحليل عملي مخصّص لكل نوع:**
  - **`CT`:** وحدات `HU` الحقيقية وتصنيف ونسب الأنسجة داخل كل منطقة.
  - **`MRI`:** مقارنة نفس المنطقة عبر عدة سلاسل (`C`) مثل `T1` و`T2` و`FLAIR`.
  - **`MG`:** مقارنة الثدي الأيمن بالأيسر عبر ملفات الأرشيف.
  - **`US`:** تنعيم ضوضاء السونار (`Despeckle`) قبل تحليل التجانس والحواف.
  - **`PET`/`NM`:** إبراز البؤر الساطعة الأعلى نشاطاً في الشريحة.
- **استكشاف مكاني بـ 3 مستويات (`G`):** نظرة عامة (`9` مناطق)، متوسط (`25` منطقة)، دقيق (`64` منطقة) مع التنقل بالأسهم الأربعة.
- **لغة تلقائية وخصوصية كاملة:** العربية على ويندوز العربي (`RTL`) والإنجليزية لغيره (`LTR`)، وبيانات المريض مخفية افتراضياً (`Alt+P`).

## التشغيل من المصدر (للمطورين)
```bash
python -m pip install -r requirements.txt
python main.py
```

## English
Lightweight, 100% offline **PySide6 (Qt)** desktop app for blind radiologists and clinicians to explore **all image DICOM modalities** (`CT`, `MRI`, `CR`, `DX`, `MG`, `US`, `PT`, `NM`, `XA`) spatially via arrow keys and rich deterministic spoken descriptions (`pyttsx3`). Rejects non-image DICOM files. Automatically selects Arabic on Arabic Windows and English otherwise, with patient details hidden by default (`Alt+P`).
