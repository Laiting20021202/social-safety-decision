"""Shared OpenArm architecture with archived project imagery; no ROS/GPU/hardware I/O."""
from pathlib import Path
from xml.etree import ElementTree as ET
from html import escape
import argparse, base64, io, json, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
import mpl_toolkits
local_toolkits=Path(matplotlib.__file__).resolve().parent.parent/'mpl_toolkits'
if local_toolkits.exists():
    mpl_toolkits.__path__=[str(local_toolkits),*mpl_toolkits.__path__]
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
ASSETS=ROOT/'results/motion_architecture/assets'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,default=ASSETS.parent)
parser.add_argument('--font-dir',type=Path,default=Path('/usr/share/fonts/truetype/dejavu'))
args=parser.parse_args()
OUT=args.output_dir.resolve()
OUT.mkdir(parents=True,exist_ok=True)
W,H,SCALE=2400,1280,1.5
INK='#173246'; MUTED='#526777'; BLUE='#386D9A'; TEAL='#207F7A'; AMBER='#A46D24'; PURPLE='#6B6098'
BG='#FFFFFF'
shapes=[]; words=[]; edges=[]; pictures=[]; nodes={}; groups={}

# Render only saved estimated points from the same exposure as the RViz image.
with np.load(ASSETS/'temporal-scene.npz') as z:
    xyz=z['xyz']; rgb=z['rgb']; boxes=z['boxes_mm']/1000.
assert len(xyz)==10614
fig=plt.figure(figsize=(6.4,3.8),facecolor='#25323D')
ax=fig.add_subplot(111,projection='3d',facecolor='#25323D')
ax.scatter(*xyz.T,c=rgb[:,:3]/255.,s=.65,depthshade=False,rasterized=True)
for b in boxes:
    lo,hi=b[:3],b[3:]
    for bits in [(i,j,k) for i in [0,1] for j in [0,1] for k in [0,1]]:
        p=np.where(bits,hi,lo)
        for axis in range(3):
            if bits[axis]==0:
                q=p.copy();q[axis]=hi[axis]
                ax.plot(*np.array([p,q]).T,color='#FFAF43',lw=1.15)
ax.view_init(elev=22,azim=-115)
ax.set_xlim(.11,.64);ax.set_ylim(-.25,.35);ax.set_zlim(-.03,.43)
ax.set_box_aspect((.53,.60,.46),zoom=1.65);ax.set_axis_off()
fig.subplots_adjust(0,0,1,1)
scene_image=io.BytesIO()
fig.savefig(scene_image,format='png',dpi=190,facecolor=fig.get_facecolor(),pad_inches=0)
scene_image.seek(0)
plt.close(fig)

def rect(key,x,y,w,h,fill='white',stroke=INK,parent='1',radius=12,width=1.7):
    nodes[key]=(x,y,w,h)
    shapes.append(dict(id=key,x=x,y=y,w=w,h=h,fill=fill,stroke=stroke,parent=parent,radius=radius,width=width))

def text(key,x,y,w,label,size=21,color=INK,bold=False,parent='1',align='left'):
    words.append(dict(id=key,x=x,y=y,w=w,h=size*1.4,label=label,size=size,color=color,bold=bold,parent=parent,align=align))

def group(key,x,y,w,h,title,subtitle,fill,stroke):
    rect(key,x,y,w,h,fill,stroke,width=1.3)
    groups[key]=(x,y)
    text(key+'-title',x+25,y+18,w-50,title,29,stroke,True,key)
    text(key+'-subtitle',x+25,y+63,w-50,subtitle,19,MUTED,parent=key)

def box(key,x,y,w,h,title,lines=(),fill='white',stroke=INK,parent='1',ts=24,ds=19):
    rect(key,x,y,w,h,fill,stroke,parent)
    text(key+'-title',x+20,y+13,w-40,title,ts,stroke,True,parent)
    for i,line in enumerate(lines):text(key+'-line-'+str(i),x+20,y+50+28*i,w-40,line,ds,MUTED,parent=parent)

def pic(key,path,x,y,w,h,parent='1'):
    nodes[key]=(x,y,w,h)
    pictures.append(dict(id=key,path=path,x=x,y=y,w=w,h=h,parent=parent))

def arrow(key,pts,color=INK,dashed=False,source=None,target=None,head=True,width=2.5):
    edges.append(dict(id=key,pts=pts,color=color,dashed=dashed,source=source,target=target,head=head,width=width))

text('title',30,24,1000,'OpenArm motion control',39,INK,True)
rect('init-badge',1095,25,695,56,'#EDF7F5','#BCDAD4',radius=10,width=1)
text('init-label',1118,36,650,'t0 RGB-D anchor  →  RGB thereafter',25,TEAL,True)
text('subtitle',30,78,1000,'Shared perception, motion generation and closed-loop planning',21,MUTED)

group('motion',30,130,550,1060,'Motion reference','Demonstration + task-conditioned motion','#F1F5FA',BLUE)
pic('demo-photo',ASSETS/'demonstration.jpg',60,235,490,276,'motion')
text('demo-label',60,526,490,'Recorded hand-guided demonstration',22,BLUE,True,'motion')
box('rbf',60,630,285,255,'Gaussian RBF',(),fill='white',stroke=BLUE,parent='motion',ts=24)
box('ik',375,630,175,255,'IK',(),fill='white',stroke=BLUE,parent='motion',ts=26)
text('task-poses',389,577,155,'Pick / place poses',17,BLUE,parent='motion')
arrow('demo-to-rbf',[(202,562),(202,630)],BLUE,source='demo-photo',target='rbf')
text('phase-label',222,574,115,'Phase s',19,BLUE,parent='motion')
arrow('task-to-ik',[(462,607),(462,630)],BLUE,target='ik')

# Actual Gaussian-RBF carry references: all seven curves remain editable polylines.
reference=json.loads((ASSETS/'rbf-reference-samples.json').read_text())
s=np.asarray(reference['phase'],dtype=float)
q=np.asarray(reference['q_reference'],dtype=float)
assert s.shape==(101,) and q.shape==(101,7) and np.isfinite(q).all()
gx,gy,gw,gh=99,712,218,119
qlo,qhi=float(q.min()),float(q.max())
arrow('chart-y',[(gx,gy+gh),(gx,gy-5)],MUTED,head=False,width=1.2)
arrow('chart-x',[(gx,gy+gh),(gx+gw+4,gy+gh)],MUTED,head=False,width=1.2)
palette=['#28679B','#D27B36','#377D65','#7961A5','#BD5E75','#6B8D36','#738190']
for j,col in enumerate(palette):
    yy=gy+gh-(q[:,j]-qlo)/(qhi-qlo)*gh
    arrow('rbf-joint-'+str(j+1),list(zip(gx+s*gw,yy)),col,head=False,width=2)
text('chart-y-label',79,679,240,'q (rad) · 7 joints',16,MUTED,parent='motion')
text('chart-0',94,835,35,'0',15,MUTED,parent='motion')
text('chart-1',305,835,35,'1',15,MUTED,parent='motion')
text('chart-phase',158,849,150,'Motion phase',16,MUTED,parent='motion')
# A small native gripper coordinate glyph, schematic rather than fabricated hardware.
rect('ik-palm',414,718,74,20,'#DDE6EF',BLUE,'motion',radius=2,width=1.7)
rect('ik-finger-left',414,738,13,44,'#DDE6EF',BLUE,'motion',radius=2,width=1.7)
rect('ik-finger-right',475,738,13,44,'#DDE6EF',BLUE,'motion',radius=2,width=1.7)
arrow('ik-z',[(451,745),(451,684)],BLUE,head=True,width=2)
arrow('ik-y',[(451,745),(517,745)],TEAL,head=True,width=2)
arrow('ik-x',[(451,745),(411,794)],'#B77536',head=True,width=2)
text('ik-z-label',457,680,25,'z',17,BLUE,parent='motion')
text('ik-y-label',515,729,25,'y',17,TEAL,parent='motion')
text('ik-x-label',395,787,25,'x',17,'#B77536',parent='motion')
text('ik-note1',394,818,145,'Constrained',18,BLUE,parent='motion')
text('ik-note2',394,846,145,'task endpoints',17,MUTED,parent='motion')
arrow('rbf-to-trajectory',[(202,885),(202,941),(305,941),(305,1000)],BLUE,source='rbf',target='trajectory')
arrow('ik-to-trajectory',[(462,885),(462,941),(305,941)],BLUE,source='ik',head=False)
text('adaptation-label',137,955,350,'Endpoint adaptation',20,BLUE,parent='motion')
box('trajectory',60,1000,490,102,'Seven-joint trajectory',('Quintic Profile  ·  q_ref(s)',),fill='#E4EDF8',stroke=BLUE,parent='motion',ts=26,ds=21)
text('reference-note',60,1134,490,'RBF motion shape + IK target poses',20,MUTED,parent='motion')

group('perception',620,130,1170,400,'Visual scene update','Chest RGB → Temporal MASt3R → registered collision scene','#F0F8F6',TEAL)
pic('rgb-photo',ASSETS/'chest-rgb.jpg',650,245,290,163,'perception')
text('rgb-caption',650,421,290,'Chest RGB',24,TEAL,True,'perception')
text('rgb-note',650,458,290,'Real observation',18,MUTED,parent='perception')
box('temporal',1000,245,380,205,'Temporal MASt3R',(),fill='#E1F0EB',stroke=TEAL,parent='perception',ts=29)
for i in [2,1,0]:rect('model-layer-'+str(i),1033+7*i,311-10*i,61,39,'#F8FCFB',TEAL,'perception',radius=4,width=1.5)
text('model-memory1',1123,303,235,'3D + temporal',20,TEAL,True,'perception')
text('model-memory2',1123,332,235,'memory',20,TEAL,True,'perception')
text('model-output',1020,400,340,'Pointmaps + temporal labels',21,MUTED,parent='perception')
pic('world-photo',scene_image,1440,245,320,190,'perception')
text('world-caption',1440,442,320,'Metric scene estimate',23,TEAL,True,'perception')
text('world-note',1440,478,320,'Retained occupancy',18,MUTED,parent='perception')
arrow('rgb-temporal',[(940,326),(1000,326)],TEAL,source='rgb-photo',target='temporal')
arrow('temporal-world',[(1380,326),(1440,326)],TEAL,source='temporal',target='world-photo')
arrow('scene-to-planning',[(1600,530),(1600,590)],TEAL,source='perception',target='planning')
text('scene-edge',1620,545,170,'Collision scene',18,TEAL)

group('planning',620,590,1170,600,'MoveIt planning','Current joints + complete remaining path','#FCF7EF',AMBER)
pic('rviz-photo',ASSETS/'moveit-rviz.png',650,710,610,466,'planning')
rect('rviz-badge',665,725,233,30,'#24313B','#24313B','planning',radius=4,width=0)
text('rviz-badge-label',676,728,220,'RViz · recorded scene',16,'#E6EDF2',parent='planning')
box('check',1320,720,410,85,'Check remaining path',('Robot + pouch + updated scene',),fill='#FFF3DC',stroke=AMBER,parent='planning',ts=25,ds=18)
box('rrt',1320,855,410,85,'RRTConnect',('No valid route → HOLD',),fill='#FFF3DC',stroke=AMBER,parent='planning',ts=25,ds=18)
box('revalidate',1320,985,410,85,'Retime + revalidate',('Full replacement trajectory',),fill='#FFF3DC',stroke=AMBER,parent='planning',ts=25,ds=18)
box('gate',1320,1115,410,60,'Execution gate',(),fill='#F7E6C8',stroke=AMBER,parent='planning',ts=26)
arrow('check-rrt',[(1525,805),(1525,855)],AMBER,source='check',target='rrt')
text('blocked',1545,818,140,'Blocked',18,AMBER,parent='planning')
arrow('rrt-retime',[(1525,940),(1525,985)],AMBER,source='rrt',target='revalidate')
arrow('retime-gate',[(1525,1070),(1525,1115)],AMBER,source='revalidate',target='gate')
text('pass-label',1545,1081,140,'Pass',18,TEAL,parent='planning')
arrow('check-clear-gate',[(1730,762),(1750,762),(1750,1090),(1660,1090),(1660,1115)],TEAL,source='check',target='gate')
text('clear-label',1660,818,85,'Clear',18,TEAL,parent='planning')
arrow('reference-to-planning',[(550,1050),(620,1050)],BLUE,source='trajectory',target='planning')

group('execution',1830,130,540,1060,'Execution','Checked trajectory → execution backend','#F6F4FA',PURPLE)
box('sim',1860,240,480,410,'Isaac / PhysX',(),stroke=PURPLE,parent='execution',ts=29)
pic('sim-photo',ASSETS/'isaac-execution.png',1880,300,440,262,'execution')
text('sim-command',1880,581,440,'Joint position targets',23,PURPLE,True,'execution')
text('sim-note',1880,618,440,'Simulation recording',18,MUTED,parent='execution')
box('hardware',1860,720,480,410,'Physical OpenArm',(),stroke=PURPLE,parent='execution',ts=29)
pic('hardware-photo',ASSETS/'physical-openarm.jpg',1880,780,440,248,'execution')
text('hardware-jtc',1880,1041,440,'ROS 2 JointTrajectoryController',22,PURPLE,True,'execution')
text('hardware-note',1880,1083,440,'Short trajectory segments',20,MUTED,parent='execution')
arrow('gate-to-sim',[(1730,1145),(1808,1145),(1808,440),(1860,440)],PURPLE,source='gate',target='sim')
arrow('backend-to-hardware',[(1808,915),(1860,915)],PURPLE,target='hardware')
arrow('sim-feedback',[(2340,590),(2385,590),(2385,1233)],PURPLE,True,source='sim',head=False)
arrow('hardware-feedback',[(2340,1090),(2385,1090)],PURPLE,True,source='hardware',head=False)
arrow('feedback-planner',[(2385,1233),(1100,1233),(1100,1190)],PURPLE,True,target='planning')
text('feedback-label',1320,1200,1000,'Measured joints q(t) + execution status',22,PURPLE)

def font(size,bold=False):
    return ImageFont.truetype(str(args.font_dir/('DejaVuSans'+('-Bold' if bold else '')+'.ttf')),round(size*SCALE))
probe=ImageDraw.Draw(Image.new('RGB',(1,1)))
text_boxes=[]
for t in words:
    tw=probe.textlength(t['label'],font=font(t['size'],t['bold']))/SCALE
    assert tw<=t['w'],f"{t['id']}: width {tw:.1f} > {t['w']}"
    text_boxes.append((t['id'],probe.textbbox((t['x']*SCALE,(t['y']+t['h']/2)*SCALE),t['label'],font=font(t['size'],t['bold']),anchor='lm')))
overlaps=[]
for i,(aid,b) in enumerate(text_boxes):
    for bid,c in text_boxes[i+1:]:
        if min(b[2],c[2])-max(b[0],c[0])>1 and min(b[3],c[3])-max(b[1],c[1])>1:overlaps.append([aid,bid])
assert not overlaps,overlaps

mx=ET.Element('mxfile',host='app.diagrams.net',version='26.0.0')
diagram=ET.SubElement(mx,'diagram',id='shared-control',name='Unified motion architecture')
model=ET.SubElement(diagram,'mxGraphModel',page='1',pageWidth=str(W),pageHeight=str(H),grid='1',gridSize='10',adaptiveColors='auto')
root=ET.SubElement(model,'root');ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
def geometry(c,p):
    dx,dy=groups.get(p['parent'],(0,0))
    ET.SubElement(c,'mxGeometry',x=str(p['x']-dx),y=str(p['y']-dy),width=str(p['w']),height=str(p['h']),attrib={'as':'geometry'})

# The image data are embedded in both editable draw.io and portable SVG.
for p in pictures:
    raw=Image.open(p['path']).convert('RGB')
    raw.thumbnail((1000,750),Image.Resampling.LANCZOS)
    b=io.BytesIO();raw.save(b,format='JPEG',quality=94)
    p['b64']=base64.b64encode(b.getvalue()).decode()
for s0 in shapes:
    style=f"rounded=1;arcSize=8;fillColor={s0['fill']};strokeColor={s0['stroke']};strokeWidth={s0['width']};"
    if s0['id'] in groups:style+='container=1;collapsible=0;recursiveResize=0;'
    c=ET.SubElement(root,'mxCell',id=s0['id'],parent=s0['parent'],vertex='1',style=style);geometry(c,s0)
for p in pictures:
    c=ET.SubElement(root,'mxCell',id=p['id'],parent=p['parent'],vertex='1',style='shape=image;imageAspect=0;aspect=fixed;image=data:image/jpeg,'+p['b64']+';')
    geometry(c,p)
for e in edges:
    sty=f"rounded=0;strokeColor={e['color']};strokeWidth={e['width']};endArrow={'block' if e['head'] else 'none'};endFill=1;jumpStyle=arc;"
    if e['dashed']:sty+='dashed=1;dashPattern=6 4;'
    attrs=dict(id=e['id'],parent='1',edge='1')
    for tag,pt in [('source',e['pts'][0]),('target',e['pts'][-1])]:
        key=e[tag]
        if key:
            attrs[tag]=key;x,y,w,h=nodes[key]
            port='exit' if tag=='source' else 'entry'
            sty+=f'{port}X={(pt[0]-x)/w};{port}Y={(pt[1]-y)/h};{port}Perimeter=0;'
    attrs['style']=sty;c=ET.SubElement(root,'mxCell',attrs)
    g=ET.SubElement(c,'mxGeometry',relative='1',attrib={'as':'geometry'})
    for tag,pt in [('sourcePoint',e['pts'][0]),('targetPoint',e['pts'][-1])]:ET.SubElement(g,'mxPoint',x=str(pt[0]),y=str(pt[1]),attrib={'as':tag})
    if len(e['pts'])>2:
        a=ET.SubElement(g,'Array',attrib={'as':'points'})
        for x,y in e['pts'][1:-1]:ET.SubElement(a,'mxPoint',x=str(float(x)),y=str(float(y)))
for t in words:
    style=f"text;html=0;align=left;verticalAlign=middle;spacing=0;strokeColor=none;fillColor=none;fontColor={t['color']};fontFamily=DejaVu Sans;fontSize={t['size']};fontStyle={int(t['bold'])};"
    c=ET.SubElement(root,'mxCell',id=t['id'],value=t['label'],parent=t['parent'],vertex='1',style=style);geometry(c,t)
ids=[c.get('id') for c in root];assert len(ids)==len(set(ids))
for c in root:
    for a in ['parent','source','target']:
        if c.get(a):assert c.get(a) in ids
ET.indent(mx)
ET.ElementTree(mx).write(OUT/'openarm-unified-motion.drawio',encoding='utf-8',xml_declaration=True)
ET.parse(OUT/'openarm-unified-motion.drawio')

svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>']
im=Image.new('RGB',(round(W*SCALE),round(H*SCALE)),'white');d=ImageDraw.Draw(im)
def scaled(pts):return [(x*SCALE,y*SCALE) for x,y in pts]
for a in shapes:
    svg.append(f'<rect x="{a["x"]}" y="{a["y"]}" width="{a["w"]}" height="{a["h"]}" rx="{a["radius"]}" fill="{a["fill"]}" stroke="{a["stroke"]}" stroke-width="{a["width"]}"/>')
    d.rounded_rectangle((a['x']*SCALE,a['y']*SCALE,(a['x']+a['w'])*SCALE,(a['y']+a['h'])*SCALE),radius=a['radius']*SCALE,fill=a['fill'],outline=a['stroke'],width=max(1,round(a['width']*SCALE)))
for p in pictures:
    svg.append(f'<image x="{p["x"]}" y="{p["y"]}" width="{p["w"]}" height="{p["h"]}" preserveAspectRatio="none" href="data:image/jpeg;base64,{p["b64"]}"/>')
    img=Image.open(io.BytesIO(base64.b64decode(p['b64']))).resize((round(p['w']*SCALE),round(p['h']*SCALE)),Image.Resampling.LANCZOS)
    im.paste(img,(round(p['x']*SCALE),round(p['y']*SCALE)))
for e in edges:
    pts=e['pts'];col=e['color'];dash=' stroke-dasharray="10 7"' if e['dashed'] else ''
    svg.append('<polyline points="'+' '.join(f'{float(x):.3f},{float(y):.3f}' for x,y in pts)+f'" fill="none" stroke="{col}" stroke-width="{e["width"]}" stroke-linejoin="round"{dash}/>')
    for a,b in zip(pts,pts[1:]):
        if not e['dashed']:d.line(scaled([a,b]),fill=col,width=max(1,round(e['width']*SCALE)))
        else:
            dx,dy=b[0]-a[0],b[1]-a[1];ll=math.hypot(dx,dy)
            for st in range(0,math.ceil(ll),17):
                en=min(ll,st+10);d.line(scaled([(a[0]+dx*st/ll,a[1]+dy*st/ll),(a[0]+dx*en/ll,a[1]+dy*en/ll)]),fill=col,width=round(e['width']*SCALE))
    if e['head']:
        a,b=pts[-2:];dx,dy=b[0]-a[0],b[1]-a[1];ll=math.hypot(dx,dy);ux,uy=dx/ll,dy/ll
        tri=[b,(b[0]-12*ux+5*uy,b[1]-12*uy-5*ux),(b[0]-12*ux-5*uy,b[1]-12*uy+5*ux)]
        svg.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in tri)+f'" fill="{col}"/>');d.polygon(scaled(tri),fill=col)
for t in words:
    x=t['x'];y=t['y']+t['h']/2
    svg.append(f'<text x="{x}" y="{y}" dominant-baseline="central" font-family="DejaVu Sans, sans-serif" font-size="{t["size"]}" font-weight="{700 if t["bold"] else 400}" fill="{t["color"]}">{escape(t["label"])}</text>')
    d.text((x*SCALE,y*SCALE),t['label'],font=font(t['size'],t['bold']),fill=t['color'],anchor='lm')
svg.append('</svg>')
(OUT/'openarm-unified-motion.svg').write_text('\n'.join(svg),encoding='utf-8')
ET.parse(OUT/'openarm-unified-motion.svg')
im.save(OUT/'openarm-unified-motion.png',optimize=True)
(OUT/'verification.json').write_text(json.dumps({'cells':len(ids),'text_labels':len(words),'pictures':len(pictures),'edges_and_curve_paths':len(edges),'text_overlap_pairs':overlaps,'xml_well_formed':True,'embedded_images':True,'pointcloud_count':len(xyz),'drawio_cli_export':False,'renderer':'Shared native geometry + SVG + Pillow; archived point cloud via matplotlib'},indent=2)+'\n')
print(f'Created unified diagram: {len(words)} labels, {len(pictures)} project-image panels, {len(ids)} native cells; no text overflow/overlap.')
