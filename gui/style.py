"""High-contrast accessible stylesheet for DICOM Explorer."""


def stylesheet(rtl: bool = True) -> str:
    align = "right" if rtl else "left"
    return f"""
    QWidget {{
        background-color: #0D161C;
        color: #F2F7FA;
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 14px;
    }}
    QLabel#title {{
        font-size: 24px;
        font-weight: 700;
        color: #FFFFFF;
        text-align: {align};
    }}
    QLabel#h2 {{
        font-size: 17px;
        font-weight: 700;
        color: #8FE0F4;
    }}
    QLabel#report {{
        background-color: #14222B;
        border: 1px solid #2A4758;
        border-radius: 10px;
        padding: 12px 14px;
        font-size: 15px;
    }}
    QLabel[tone="info"] {{
        background-color: #153042;
        border: 1px solid #2D6785;
        border-radius: 8px;
        padding: 10px 14px;
    }}
    QLabel[tone="error"] {{
        background-color: #421B1B;
        border: 1px solid #AD4242;
        border-radius: 8px;
        padding: 10px 14px;
    }}
    QPushButton, QCheckBox {{
        background-color: #1A3140;
        color: #FFFFFF;
        border: 2px solid #35627C;
        border-radius: 8px;
        padding: 8px 14px;
        font-weight: 600;
    }}
    QPushButton:hover, QPushButton:focus, QCheckBox:focus {{
        border-color: #74D8F0;
        background-color: #234459;
    }}
    QPushButton[kind="primary"] {{
        background-color: #136B80;
        border-color: #54C4DE;
    }}
    QPushButton:disabled {{
        color: #93A7B5;
        border-color: #294150;
    }}
    """
