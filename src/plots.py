from math import ceil, floor, isfinite, log10
from reportlab.lib.colors import HexColor

INK = HexColor("#203a40")
GRAY = HexColor("#a8b5b3")
GREEN = HexColor("#12685d")
BLUE, CORAL = HexColor("#386a8a"), HexColor("#a85641")
LABEL = {"flow":"Flow", "mca":"MCA"}
LAYOUT_HEIGHTS = {"conditions":185, "orders":185}

def draw_dispatch_scene(c, scene):
    cell = 22
    for panel, routes in enumerate(scene["cases"]):
        left = 23 + 249 * panel
        def xy(point):
            x, y = point
            return left + (x - .5) * cell, 151 - (y - 5.5) * cell

        c.setFillGray(.10)
        c.setFont("Times-Roman", 11)
        c.drawString(left, 155, "(a)  Initial assignment" if panel == 0 else "(b)  After order exchange")
        for y in range(6, 12):
            for x in range(1, 10):
                px, py = xy((x,y))
                c.setFillGray(.78 if scene["mask"][y][x] else 1)
                c.setStrokeGray(.83)
                c.setLineWidth(.32)
                c.rect(px-cell/2,py-cell/2,cell,cell,fill=1,stroke=1)

        for route, colour, dash in zip(routes, ("#263d56","#875046"), ([],[3.6,2.3])):
            pts = [xy(p) for p in route["path"]]
            path = c.beginPath()
            path.moveTo(*pts[0])
            for a,b in zip(pts,pts[1:]):
                if a != b:
                    path.lineTo(*b)
            c.setStrokeColor(HexColor(colour))
            c.setLineWidth(1.65)
            c.setLineJoin(1)
            c.setDash(dash)
            c.drawPath(path)
            c.setDash([])
            x,y=pts[0]
            c.setFillColor(HexColor(colour))
            c.circle(x,y,3.25,stroke=0,fill=1)
            c.setFont("Times-Italic",9)
            c.drawString(x+4,y+4,str(route["uav"]))

        for route in routes:
            for key,mark in (("pickup","P"),("drop","D")):
                x,y=xy(route[key])
                c.setFillGray(1)
                c.setStrokeGray(.12)
                c.setLineWidth(.8)
                c.rect(x-2.3,y-2.3,4.6,4.6,stroke=1,fill=1)

                offset = 6 if key == "pickup" else 0
                label_y = y + (6 if key=="pickup" else 8)
                c.setFillGray(.08)
                c.setFont("Times-Italic",8.8)
                c.drawString(x+offset-5,label_y,mark)
                c.setFont("Times-Roman",6.4)
                c.drawString(x+offset+1,label_y-1.8,str(route["order"]))

def draw_interventions(c, summary):
    arms = [summary["estimates"][name]["cells"] for name in ("disabled", "first-divergence")]
    step = .04
    lower = floor(min(row["ci"][0] for arm in arms for row in arm) / step)
    upper = ceil(max(row["ci"][1] for arm in arms for row in arm) / step)
    bottom, top = 44, 186
    def y(value):
        return bottom + (value / step - lower) * (top - bottom) / (upper - lower)

    ink = HexColor("#303030")
    c.setStrokeColor(ink)
    c.setFillColor(ink)
    c.setLineWidth(.6)
    for panel, letter in enumerate(("a", "b")):
        left = 40 + panel * 246
        right = left + 203
        c.setFont("Helvetica", 10)
        c.drawString(left, top + 8, "(" + letter + ")")
        c.setFont("Helvetica", 8)
        c.line(left, bottom, left, top)
        c.line(left, bottom, right, bottom)
        c.line(left, y(0), right, y(0))
        for tick in range(lower, upper + 1):
            pos = y(tick * step)
            c.line(left - 3, pos, left, pos)
            c.drawRightString(left - 5, pos - 2.7, f"{tick * step:.2f}" if tick else "0")
        for j, label in enumerate(("Compact D","Compact R","Wide D","Wide R")):
            center = left + (j + .5) * (right - left) / 4
            c.drawCentredString(center, bottom - 13, label)
            for k, color in enumerate(("#5988ab", "#db957f")):
                row = arms[k][4*panel+j]
                x = center + (-6 if k == 0 else 6)
                end = y(row["mean"])
                c.setFillColor(HexColor(color))
                c.rect(x-5, min(y(0),end), 10, abs(end-y(0)), stroke=0, fill=1)
                lo,hi = map(y,row["ci"])
                c.line(x,lo,x,hi)
                c.line(x-2.5,lo,x+2.5,lo)
                c.line(x-2.5,hi,x+2.5,hi)
                c.setFillColor(ink)
    c.saveState()
    c.translate(8,(bottom+top)/2)
    c.rotate(90)
    c.setFont("Helvetica",8)
    c.drawCentredString(0,0,"Delivery gain (orders/tick)")
    c.restoreState()

def draw_external_baselines(c, summary):

    stats = summary["comparisons"]
    baselines = [key.split("/",1)[1] for key in stats if key.startswith("r19/")]
    if not 1<=len(baselines)<=2 or set(baselines)-set(LABEL):
        raise ValueError("expected one or two external dispatch comparisons")
    cases = [(motion,base,stats[motion+"/"+base]) for motion in ("r19","reservation") for base in baselines]
    bounds = []
    for motion,base,entry in cases:
        lo,hi = entry["ci_family" if motion=="r19" else "ci95"]
        if (not all(map(isfinite,(lo,hi,entry["mean"]))) or not lo<=entry["mean"]<=hi
                or sum(entry["wtl"])!=summary["paired_tapes"]):
            raise ValueError("invalid external baseline contrast")
        bounds.append((lo,hi))
    low=min(0,min(lo for lo,_ in bounds))
    high=max(0,max(hi for _,hi in bounds))
    rough=max(high-low,.02)/5
    mag=10**floor(log10(rough))
    step=next((size*mag for size in (1,2,2.5,5,10) if size*mag>=rough))
    left_tick,right_tick=floor(low/step),ceil(high/step)
    if left_tick==right_tick:
        left_tick,right_tick=-1,1
    left, right, bottom, top = 96, 405, 53, 153
    def y(value):
        return bottom + (value / step - left_tick) * (top-bottom) / (right_tick-left_tick)

    c.saveState()
    try:
        c.setLineWidth(.6)
        c.setStrokeGray(.15)
        c.setFillGray(.1)
        c.setFont("Times-Roman",9)
        c.line(left,bottom,left,top)
        c.line(left,y(0),right,y(0))
        for k in range(left_tick,right_tick+1):
            pos=y(k*step)
            c.line(left-3,pos,left,pos)
            c.drawRightString(left-6,pos-3,f"{k*step:.3g}")
        c.saveState()
        c.translate(left-34,(bottom+top)/2)
        c.rotate(90)
        c.drawCentredString(0,0,"Delivery gain (orders/tick)")
        c.restoreState()
        colors=(BLUE,CORAL)
        for i,((motion,base,entry),(lo,hi)) in enumerate(zip(cases,bounds)):
            group,offset=divmod(i,len(baselines))
            center=left+(group+.5)*(right-left)/2
            x=center+(offset-(len(baselines)-1)/2)*27
            value=y(entry["mean"])
            c.setFillColor(colors[offset])
            c.rect(x-11,min(value,y(0)),22,abs(value-y(0)),fill=1,stroke=0)
            c.line(x,y(lo),x,y(hi))
            for cap in (lo,hi):
                c.line(x-3,y(cap),x+3,y(cap))
            if offset==0:
                c.setFillGray(.1)
                c.drawCentredString(center,bottom-13,"SA-JRP" if group==0 else "Reservation")
        for i,base in enumerate(baselines):
            x=305+51*i
            c.setFillColor(colors[i])
            c.rect(x,159,9,7,fill=1,stroke=0)
            c.setFillGray(.1)
            c.drawString(x+13,159,LABEL[base])
    finally:
        c.restoreState()

def label(c,x,y,s,size=9,bold=False):
    c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
    c.setFillColor(INK)
    c.drawString(x,y,s)

def draw_plot(c,name,summary):
    blue, coral = HexColor("#5988ab"), HexColor("#db957f")
    def panel(left, title, series, categories, low, high, ticks, *, top_margin=23,
              interval_key="ci", emphasize_zero=False):
        base = 44
        height = LAYOUT_HEIGHTS[name]-base-top_margin
        y = lambda v: base+(v-low)*height/(high-low)
        label(c,left,LAYOUT_HEIGHTS[name]-10,title,9,True)
        for tick in ticks:
            zero_line = emphasize_zero and tick == 0
            c.setLineWidth(.8 if zero_line else .35)
            c.setStrokeColor(INK if zero_line else GRAY)
            c.line(left+27,y(tick),left+233,y(tick))
            label(c,left,y(tick)-3,f"{tick:g}",7)
        step=204/len(categories)
        bar=min(14, step/(len(series)+2))
        for j,cat in enumerate(categories):
            center=left+28+(j+.5)*step
            c.setFillColor(INK)
            c.setFont("Helvetica",7)
            c.drawCentredString(center,base-10,cat)
            for k,(color,data) in enumerate(series):
                x=center+(k-(len(series)-1)/2)*bar
                z=data[j]
                c.setFillColor(color)
                c.rect(x-bar*.45,min(y(0),y(z["mean"])),bar*.90,abs(y(z["mean"])-y(0)),fill=1,stroke=0)
                c.setStrokeColor(INK)
                c.setLineWidth(.75)
                lo,hi=map(y,z[interval_key])
                c.line(x,lo,x,hi)
                for v in (lo,hi): c.line(x-2,v,x+2,v)
    if name=="conditions":
        cats=["Compact D","Compact R","Wide D","Wide R"]
        for i,title in enumerate(("a   24 vehicles, 120 ticks","b   32 vehicles, 180 ticks")):
            series=[(color,summary["comparisons"][arm]["throughput"]["cells"][4*i:4*i+4])
                    for color,arm in ((blue,"r18"),(coral,"reservation"))]
            panel(250*i,title,series,cats,0,.55,(0,.2,.4))
    elif name=="orders":
        cohorts = summary["orders"]["joint_zero"]
        phases = ("initial", "early_repeat", "late_repeat")
        endpoints = ((blue, "net_pp"), (coral, "ontime30_pp"))
        series = [(color, [cohorts[p]["metrics"][key] for p in phases])
                  for color, key in endpoints]
        panel(0, "a   Completion gain (percentage points)", series,
              ["Initial", "Early waves", "Late waves"], 0, 6, (0, 2, 4, 6),
              top_margin=48, interval_key="ci95", emphasize_zero=True)
        for x, color, title in ((27, blue, "By mission end"), (116, coral, "Within 30 ticks")):
            c.setFillColor(color)
            c.rect(x, LAYOUT_HEIGHTS[name]-37, 7, 7, fill=1, stroke=0)
            label(c, x+10, LAYOUT_HEIGHTS[name]-36, title, 8)

        metrics = cohorts["all"]["metrics"]
        components = ("shared_time", "new_only_time", "old_only_time", "saved")
        panel(250, "b   Waiting time saved (ticks/order)",
              [(GREEN, [metrics[key] for key in components])],
              ["Both", "Revised only", "Prior only", "Total"], -2, 4, (-2, 0, 2, 4),
              top_margin=48, interval_key="ci95", emphasize_zero=True)
        c.setStrokeColor(GRAY)
        c.setLineWidth(.5)
        c.setDash(2,2)
        c.line(431,44,431,LAYOUT_HEIGHTS[name]-48)
        c.setDash()
        return
