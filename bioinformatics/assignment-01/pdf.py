from fpdf import FPDF

pdf = FPDF()
pdf.add_page()
pdf.set_font("Arial", size=12)

# Open python file and write its content to PDF
with open("sectionC.py", "r") as f:
    for line in f:
        pdf.multi_cell(0, 5, line)

pdf.output("SectionC.pdf")