import sys, re
sys.path.insert(0, '/home/tanmay/Downloads/research4/.venv/lib/python3.12/site-packages')
from markdown_it import MarkdownIt

md_text = open('paper/paper.md').read()
html_body = MarkdownIt('commonmark', {'html': True, 'breaks': True}).enable('table').render(md_text)

# reformat figure references: turn (figures/x.png) into embedded <figure>
def fig_sub(m):
    path = m.group(1)
    return f'__FIG__{path}__'
html_body = re.sub(r'<code>figures/([^<]+?)</code>', lambda m: f'<figure><img src="figures/{m.group(1)}" style="max-width:100%;"></figure>', html_body)

css = '''
@page { margin: 2cm; }
body { font-family: Charter, "Bitstream Charter", "Cambria", "Georgia", serif;
       max-width: 720px; margin: 40px auto; padding: 0 20px; color: #111;
       font-size: 15px; line-height: 1.55; background: #fdfdfc; }
h1 { font-size: 26px; line-height: 1.25; margin-bottom: 4px; }
h3 { font-size: 15px; font-weight: normal; color: #555; margin-top: 0; }
h2 { font-size: 17px; margin-top: 34px; border-bottom: 1px solid #ddd; padding-bottom: 3px; }
h3:not(:first-of-type) { font-weight: 600; color: #111; font-size: 14px; margin-top: 20px; }
table { border-collapse: collapse; margin: 14px 0; font-size: 12.5px; width: 100%; }
th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: left; }
th { background: #f2f2f0; }
img { display: block; margin: 14px auto; max-height: 460px; }
code { background: #f3f3f1; padding: 1px 4px; font-size: 12px; }
pre { background: #f3f3f1; padding: 10px; font-size: 12px; overflow-x: auto; }
strong { font-weight: 650; }
@media print { body { max-width: none; margin: 0; } }
'''

html = f'''<!doctype html><html><head><meta charset="utf-8">
<title>Imperceptible, universal, or surviving: pick two</title>
<style>{css}</style></head><body>{html_body}</body></html>'''
open('paper/paper.html', 'w').write(html)
print('paper.html written')
