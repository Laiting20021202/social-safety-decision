"""Small deterministic renderer for native editable architecture diagrams."""
from pathlib import Path
from xml.etree import ElementTree as ET
from html import escape
import base64
import io
import json
import math
from PIL import Image, ImageDraw, ImageFont

INK='#173246'; MUTED='#526777'; BLUE='#386D9A'; TEAL='#207F7A'
AMBER='#A46D24'; PURPLE='#6B6098'

class Figure:
    def __init__(self, name, title, subtitle, height=1800):
        self.name=name; self.w=2400; self.h=height; self.s=1.5
        self.shapes=[]; self.texts=[]; self.edges=[]; self.pictures=[]
        self.nodes={}; self.parents={}; self.groups={}
        self.text('title',40,26,2320,title,38,INK,True)
        self.text('subtitle',40,84,2320,subtitle,22,MUTED)

    def font(self, size, bold=False):
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',round(size*self.s))

    def rect(self,key,x,y,w,h,fill='white',color=INK,parent='1',width=1.6):
        self.nodes[key]=(x,y,w,h); self.parents[key]=parent
        self.shapes.append(dict(id=key,x=x,y=y,w=w,h=h,fill=fill,color=color,parent=parent,width=width))

    def text(self,key,x,y,w,label,size=20,color=INK,bold=False,parent='1'):
        self.texts.append(dict(id=key,x=x,y=y,w=w,h=size*1.4,label=label,size=size,color=color,bold=bold,parent=parent))

    def group(self,key,x,y,w,h,title,subtitle,color=TEAL,fill='#F0F8F6'):
        self.rect(key,x,y,w,h,fill,color,width=1.2)
        self.groups[key]=(x,y)
        self.text(key+'-title',x+22,y+14,w-44,title,27,color,True,key)
        if subtitle:self.text(key+'-sub',x+22,y+55,w-44,subtitle,19,MUTED,False,key)

    def card(self,key,x,y,w,h,title,lines=(),color=TEAL,fill='white',parent='1',size=20):
        self.rect(key,x,y,w,h,fill,color,parent)
        title_size=24
        while self.font(title_size,True).getlength(title)/self.s>w-36:
            title_size-=1
        assert title_size>=18,(key,title)
        self.text(key+'-title',x+18,y+13,w-36,title,title_size,color,True,parent)
        for i,line in enumerate(lines):
            self.text(key+'-line-'+str(i),x+18,y+54+28*i,w-36,line,size,MUTED,False,parent)

    def pic(self,key,path,x,y,w,h,parent='1'):
        self.nodes[key]=(x,y,w,h); self.parents[key]=parent
        self.pictures.append(dict(id=key,path=Path(path),x=x,y=y,w=w,h=h,parent=parent))

    def path(self,key,pts,color=INK,head=True,dashed=False,source=None,target=None,width=2.3):
        self.edges.append(dict(id=key,pts=pts,color=color,head=head,dashed=dashed,source=source,target=target,width=width))

    def link(self,key,source,target,color=INK,dashed=False):
        x,y,w,h=self.nodes[source]; xx,yy,ww,hh=self.nodes[target]
        self.path(key,[(x+w,y+h/2),(xx,yy+hh/2)],color,True,dashed,source,target)

    def export(self,out):
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        scale=self.s
        preview=Image.new('RGB',(round(self.w*scale),round(self.h*scale)),'white')
        draw=ImageDraw.Draw(preview)
        textboxes=[]
        for t in self.texts:
            f=self.font(t['size'],t['bold'])
            tw=draw.textlength(t['label'],font=f)/scale
            assert tw<=t['w'],(t['id'],tw,t['w'])
            bb=draw.textbbox((t['x']*scale,t['y']*scale),t['label'],font=f,anchor='lt')
            assert bb[2]<=self.w*scale and bb[3]<=self.h*scale,t['id']
            textboxes.append((t['id'],bb))
        overlaps=[]
        for i,(aid,a) in enumerate(textboxes):
            for bid,b in textboxes[i+1:]:
                if min(a[2],b[2])-max(a[0],b[0])>1 and min(a[3],b[3])-max(a[1],b[1])>1:
                    overlaps.append([aid,bid])
        assert not overlaps,overlaps

        mx=ET.Element('mxfile',host='app.diagrams.net',version='26.0.0')
        diagram=ET.SubElement(mx,'diagram',id=self.name,name=self.name)
        model=ET.SubElement(diagram,'mxGraphModel',page='1',pageWidth=str(self.w),pageHeight=str(self.h),adaptiveColors='auto')
        root=ET.SubElement(model,'root');ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
        def geometry(cell,obj):
            dx,dy=self.groups.get(obj['parent'],(0,0))
            ET.SubElement(cell,'mxGeometry',x=str(obj['x']-dx),y=str(obj['y']-dy),width=str(obj['w']),height=str(obj['h']),attrib={'as':'geometry'})
        svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">','<rect width="100%" height="100%" fill="white"/>']
        for obj in self.shapes:
            style=f"rounded=1;arcSize=8;fillColor={obj['fill']};strokeColor={obj['color']};strokeWidth={obj['width']};"
            if obj['id'] in self.groups:style+='container=1;collapsible=0;recursiveResize=0;'
            cell=ET.SubElement(root,'mxCell',id=obj['id'],parent=obj['parent'],vertex='1',style=style);geometry(cell,obj)
            svg.append(f'<rect x="{obj["x"]}" y="{obj["y"]}" width="{obj["w"]}" height="{obj["h"]}" rx="10" fill="{obj["fill"]}" stroke="{obj["color"]}" stroke-width="{obj["width"]}"/>')
            draw.rounded_rectangle(tuple(v*scale for v in (obj['x'],obj['y'],obj['x']+obj['w'],obj['y']+obj['h'])),radius=10*scale,fill=obj['fill'],outline=obj['color'],width=max(1,round(obj['width']*scale)))
        for obj in self.pictures:
            raw=Image.open(obj['path']).convert('RGB');raw.thumbnail((1000,750),Image.Resampling.LANCZOS)
            buffer=io.BytesIO();raw.save(buffer,format='JPEG',quality=94)
            b64=base64.b64encode(buffer.getvalue()).decode()
            cell=ET.SubElement(root,'mxCell',id=obj['id'],parent=obj['parent'],vertex='1',style='shape=image;imageAspect=0;image=data:image/jpeg,'+b64+';');geometry(cell,obj)
            svg.append(f'<image x="{obj["x"]}" y="{obj["y"]}" width="{obj["w"]}" height="{obj["h"]}" href="data:image/jpeg;base64,{b64}" preserveAspectRatio="none"/>')
            raw=Image.open(io.BytesIO(buffer.getvalue())).resize((round(obj['w']*scale),round(obj['h']*scale)),Image.Resampling.LANCZOS)
            preview.paste(raw,(round(obj['x']*scale),round(obj['y']*scale)))
        for e in self.edges:
            style=f"strokeColor={e['color']};strokeWidth={e['width']};endArrow={'block' if e['head'] else 'none'};endFill=1;rounded=0;"
            if e['dashed']:style+='dashed=1;dashPattern=6 4;'
            attrs=dict(id=e['id'],parent='1',edge='1')
            for tag,pt in [('source',e['pts'][0]),('target',e['pts'][-1])]:
                if e[tag]:
                    attrs[tag]=e[tag];x,y,w,h=self.nodes[e[tag]];prefix='exit' if tag=='source' else 'entry'
                    style+=f'{prefix}X={(pt[0]-x)/w};{prefix}Y={(pt[1]-y)/h};{prefix}Perimeter=0;'
            attrs['style']=style;cell=ET.SubElement(root,'mxCell',attrs)
            geo=ET.SubElement(cell,'mxGeometry',relative='1',attrib={'as':'geometry'})
            for tag,pt in [('sourcePoint',e['pts'][0]),('targetPoint',e['pts'][-1])]:
                ET.SubElement(geo,'mxPoint',x=str(pt[0]),y=str(pt[1]),attrib={'as':tag})
            if len(e['pts'])>2:
                array=ET.SubElement(geo,'Array',attrib={'as':'points'})
                for x,y in e['pts'][1:-1]:ET.SubElement(array,'mxPoint',x=str(x),y=str(y))
            dash=' stroke-dasharray="9 7"' if e['dashed'] else ''
            svg.append('<polyline points="'+' '.join(f'{x:.3f},{y:.3f}' for x,y in e['pts'])+f'" fill="none" stroke="{e["color"]}" stroke-width="{e["width"]}"{dash}/>')
            for a,b in zip(e['pts'],e['pts'][1:]):
                length=math.dist(a,b)
                if not e['dashed']:
                    draw.line([(a[0]*scale,a[1]*scale),(b[0]*scale,b[1]*scale)],fill=e['color'],width=round(e['width']*scale))
                elif length:
                    for start in range(0,math.ceil(length),16):
                        end=min(length,start+9)
                        pts=[((a[0]+(b[0]-a[0])*t/length)*scale,(a[1]+(b[1]-a[1])*t/length)*scale) for t in (start,end)]
                        draw.line(pts,fill=e['color'],width=round(e['width']*scale))
            if e['head']:
                a,b=e['pts'][-2:];length=math.dist(a,b);ux=(b[0]-a[0])/length;uy=(b[1]-a[1])/length
                triangle=[b,(b[0]-11*ux+4.5*uy,b[1]-11*uy-4.5*ux),(b[0]-11*ux-4.5*uy,b[1]-11*uy+4.5*ux)]
                svg.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in triangle)+f'" fill="{e["color"]}"/>')
                draw.polygon([(x*scale,y*scale) for x,y in triangle],fill=e['color'])
        for t in self.texts:
            style=f"text;html=0;align=left;verticalAlign=top;spacing=0;strokeColor=none;fillColor=none;fontFamily=DejaVu Sans;fontColor={t['color']};fontSize={t['size']};fontStyle={int(t['bold'])};"
            cell=ET.SubElement(root,'mxCell',id=t['id'],value=t['label'],parent=t['parent'],vertex='1',style=style);geometry(cell,t)
            svg.append(f'<text x="{t["x"]}" y="{t["y"]}" dominant-baseline="text-before-edge" font-family="DejaVu Sans, sans-serif" font-size="{t["size"]}" font-weight="{700 if t["bold"] else 400}" fill="{t["color"]}">{escape(t["label"])}</text>')
            draw.text((t['x']*scale,t['y']*scale),t['label'],font=self.font(t['size'],t['bold']),fill=t['color'],anchor='lt')
        ids=[c.get('id') for c in root];assert len(ids)==len(set(ids))
        for c in root:
            for key in ('parent','source','target'):
                assert c.get(key) is None or c.get(key) in ids
        ET.indent(mx);ET.ElementTree(mx).write(out/(self.name+'.drawio'),encoding='utf-8',xml_declaration=True)
        svg.append('</svg>');(out/(self.name+'.svg')).write_text('\n'.join(svg))
        preview.save(out/(self.name+'.png'),optimize=True)
        ET.parse(out/(self.name+'.drawio'));ET.parse(out/(self.name+'.svg'))
        report=dict(cells=len(ids),text_labels=len(self.texts),embedded_images=len(self.pictures),paths=len(self.edges),text_overlap_pairs=overlaps,xml_well_formed=True,drawio_cli_export=False,renderer='Shared native geometry rendered with Pillow and SVG')
        (out/(self.name+'-verification.json')).write_text(json.dumps(report,indent=2)+'\n')
        print(self.name,json.dumps(report))
