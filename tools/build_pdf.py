import sys
try:
    import weasyprint
except Exception as e:
    print('import fail:', e)
    sys.exit(1)
import os
os.chdir('/home/tanmay/Downloads/compression-decides/paper')
doc = weasyprint.HTML('paper.html', base_url='/home/tanmay/Downloads/compression-decides/paper/').render()
doc.write_pdf('paper.pdf')
print('pdf written', os.path.getsize('paper.pdf'))
