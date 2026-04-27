import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. استيراد البيانات
df = pd.read_csv('medical_examination.csv')

# 2. إضافة عمود 'overweight' (السمنة)
# حساب BMI = الوزن (كجم) / مربع الطول (متر)
# الطول في البيانات بالسنتيمتر، لذا نقسمه على 100
df['overweight'] = (df['weight'] / ((df['height'] / 100) ** 2) > 25).astype(int)

# 3. تطبيع البيانات (Normalize)
# جعل 0 هو القيمة الطبيعية و 1 هو أعلى من الطبيعي لكل من الكوليسترول والجلوكوز
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)

# 4. دالة رسم المخطط الفئوي (Categorical Plot)
def draw_cat_plot():
    # 5. إنشاء DataFrame للمخطط باستخدام pd.melt
    df_cat = pd.melt(df, id_vars=['cardio'], value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight'])

    # 6. تجميع البيانات وحساب عدد التكرارات
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')
    
    # 7. رسم المخطط باستخدام seaborn
    fig = sns.catplot(data=df_cat, x='variable', y='total', hue='value', col='cardio', kind='bar').fig

    # 8. حفظ المخطط
    fig.savefig('catplot.png')
    return fig

# 9. دالة رسم المخطط الحراري (Heat Map)
def draw_heat_map():
    # 10. تنظيف البيانات (تصفية الحالات الخاطئة)
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) & 
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 11. حساب مصفوفة الارتباط
    corr = df_heat.corr()

    # 12. إنشاء قناع (Mask) للمثلث العلوي لإخفاء التكرار
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 13. إعداد شكل الرسم (Figure)
    fig, ax = plt.subplots(figsize=(12, 12))

    # 14. رسم المخطط الحراري
    sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', center=0, vmin=-0.1, vmax=0.25, square=True, linewidths=.5, cbar_kws={'shrink': .45}, ax=ax)

    # 15. حفظ المخطط
    fig.savefig('heatmap.png')
    return fig
