"""Render evidence-based Temporal and RBF/IK/MoveIt module diagrams offline."""
from pathlib import Path
import argparse
import json
import numpy as np
from drawing import Figure, INK, MUTED, BLUE, TEAL, AMBER, PURPLE

ROOT=Path(__file__).resolve().parents[3]
ASSETS=ROOT/'results/motion_architecture/assets'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,default=ASSETS.parent/'details')
args=parser.parse_args()

def curves(fig,key,values,x,y,w,h,colors):
    values=np.asarray(values);lo=values.min();hi=values.max()
    fig.path(key+'-x',[(x,y+h),(x+w,y+h)],MUTED,head=False,width=1)
    fig.path(key+'-y',[(x,y),(x,y+h)],MUTED,head=False,width=1)
    for j in range(values.shape[1]):
        pts=list(zip(np.linspace(x,x+w,len(values)),y+h-(values[:,j]-lo)/(hi-lo)*h))
        fig.path(key+'-'+str(j),pts,colors[j%len(colors)],head=False,width=1.6)

def motion():
    f=Figure('rbf-ik-moveit-detail','Demonstration-trained RBF + IK + MoveIt',
        'Learn the motion shape; solve task geometry; validate the complete remaining trajectory',1770)
    f.group('fit',30,135,2340,350,'A  Offline fitting: phase-conditioned motion primitives',
        'Recorded joints and gripper state are the regression targets. Camera images are not RBF inputs.',BLUE,'#F1F5FA')
    f.pic('demo',ASSETS/'demonstration.jpg',55,225,290,163,'fit')
    f.text('demo-caption',55,405,290,'3 train / 1 holdout sessions',18,BLUE,True,'fit')
    f.text('demo-count',55,437,290,'3059 / 1016 raw frames',18,MUTED,False,'fit')
    f.card('sampling',390,225,450,220,'Segment + resample',[
        '3 carry + 2 return per session',
        'Arc length: TCP + 0.018 × joints',
        '101 normalized phases per segment',
        'Carry: 909 samples; return: 606',
        'Target: 7 joints + 1 gripper value'],BLUE,parent='fit')
    f.card('basis',895,225,550,220,'17 normalized Gaussian bases',[
        'c_i = i / 16;  sigma = 0.071875',
        'a_i(s) = exp[-0.5 ((s - c_i) / sigma)^2]',
        'phi_i(s) = a_i(s) / sum_j a_j(s)'],BLUE,parent='fit')
    s=np.linspace(0,1,101);a=np.exp(-.5*((s[:,None]-np.arange(17)[None,:]/16)/.071875)**2)
    phi=a/a.sum(1,keepdims=True)
    curves(f,'gaussian',phi,918,369,505,55,[BLUE,TEAL,'#BD5E75',AMBER])
    f.card('ridge',1500,225,425,220,'Closed-form ridge regression',[
        'min ||XW - Y||² + 0.0001 ||W||²',
        'solve(X^T X + lambda I, X^T Y)',
        'Only W is fitted',
        'No backpropagation or epochs'],BLUE,parent='fit',size=19)
    f.card('weights',1980,225,365,220,'Two linear readouts',[
        'W_carry: 17 × 8',
        'W_return: 17 × 8',
        '272 learned coefficients',
        'Route uses the first 7 outputs'],BLUE,parent='fit',size=19)
    for i,(a0,b0) in enumerate([('demo','sampling'),('sampling','basis'),('basis','ridge'),('ridge','weights')]):f.link('fit-link-'+str(i),a0,b0,BLUE)

    f.group('adapt',30,515,2340,390,'B  Runtime: RBF prior + constrained IK + Cartesian corridor',
        'Current indexed simulation route. The native route uses demonstrated waypoints with its own IK implementation.',TEAL)
    f.card('prior',55,610,430,250,'Phase → joint reference',[
        'q_rbf(s) = phi(s) W_kind[:, :7]',
        'Carry reference: 101 plotted samples'],BLUE,parent='adapt',size=19)
    q=np.asarray(json.loads((ASSETS/'rbf-reference-samples.json').read_text())['q_reference'])
    curves(f,'joint-reference',q,80,728,380,105,[BLUE,'#D27B36','#377D65','#7961A5','#BD5E75','#6B8D36','#738190'])
    f.card('ik',540,610,470,250,'Pick / place endpoint IK',[
        'URDF FK + target pose + joint seed',
        'Bounded least_squares over 7 joints',
        'Position + rotation + seed residuals',
        'URDF joint bounds; residual checks',
        'No trained encoder or decoder'],TEAL,parent='adapt')
    f.card('warp',1065,610,475,250,'Endpoint adaptation',[
        'q_w(s) = q_rbf(s)',
        '  + (1-s) [q_a - q_rbf(0)]',
        '  + s [q_b - q_rbf(1)]',
        'Clip to URDF joint bounds',
        '31 carry knots in rollout'],TEAL,parent='adapt')
    f.card('corridor',1595,610,750,250,'Cartesian shaping + SLERP + per-knot IK',[
        'p = chord + 0.45 [FK(q_w) - chord]',
        '      + [0.018, -0.055, 0.10] m × sin(pi s)',
        'Interpolate target orientations with SLERP',
        'Solve each knot from the preceding joint solution',
        'Hand-designed geometry combined with the learned prior'],TEAL,parent='adapt')
    f.path('prior-warp',[(485,840),(510,840),(510,878),(1040,878),(1040,820),(1065,820)],BLUE,source='prior',target='warp')
    f.link('ik-warp','ik','warp',TEAL);f.link('warp-corridor','warp','corridor',TEAL)

    f.group('planning',30,935,2340,500,'C  Time parameterization and closed-loop validation',
        'Measured joints + full remaining path + registered collision boxes + attached pouch',AMBER,'#FCF7EF')
    f.pic('rviz',ASSETS/'moveit-rviz.png',55,1030,355,271,'planning')
    f.text('rviz-caption',55,1324,355,'Project RViz recording',19,AMBER,True,'planning')
    f.card('profile',465,1030,430,190,'Project Quintic Profile',[
        'C² BPoly interpolation',
        'Bound velocity / acceleration / jerk',
        'Stretch segment durations',
        'Time parameterization is local'],AMBER,parent='planning',size=19)
    f.card('check',950,1030,430,190,'Check entire remainder',[
        'GetStateValidity: whole robot',
        'Current q + all remaining spans',
        'Carried pouch + wrist camera',
        'Scene freshness / frame gate'],AMBER,parent='planning',size=19)
    f.card('rejoin',1435,1030,410,190,'Try suffix reconnection',[
        'Reconnect from measured q',
        'Up to 9 suffix candidates',
        'Validate connection + suffix',
        'Fall back if no direct route'],AMBER,parent='planning',size=19)
    f.card('rrt',1900,1030,445,190,'OMPL RRTConnect',[
        'GetMotionPlan service',
        '2.0 s / 2 planning attempts',
        'Two search trees: start and goal',
        'No training or learned weights'],AMBER,parent='planning',size=19)
    f.path('shaping-profile',[(2345,735),(2385,735),(2385,1012),(680,1012),(680,1030)],TEAL,source='corridor',target='profile')
    f.link('profile-check','profile','check',AMBER);f.link('blocked-rejoin','check','rejoin',AMBER);f.link('rejoin-rrt','rejoin','rrt',AMBER)
    f.text('blocked-label',1388,1058,100,'Blocked',14,AMBER,parent='planning')
    f.card('gate',465,1260,430,125,'Execution gate',[
        'PhysX targets or native JTC',
        'Feedback: measured q + status'],PURPLE,parent='planning',size=19)
    f.card('revalidate',950,1260,895,125,'Replacement Profile → dense full-path revalidation',[
        'Keep original endpoint; start at actual measured joints',
        'stop_at_knots=True preserves validated straight spans'],AMBER,parent='planning',size=20)
    f.card('hold',1900,1260,445,125,'No valid route → HOLD',[
        'Also HOLD on stale scene,',
        'invalid input or failed revalidation'],PURPLE,parent='planning',size=19)
    f.path('valid-gate',[(1165,1220),(1165,1242),(680,1242),(680,1260)],TEAL,source='check',target='gate')
    f.text('clear-label',725,1223,80,'Clear',16,TEAL,parent='planning')
    f.path('direct-revalidate',[(1545,1220),(1545,1260)],TEAL,source='rejoin',target='revalidate')
    f.text('direct-label',1438,1228,105,'Direct pass',15,TEAL,parent='planning')
    f.path('planned-revalidate',[(2122,1220),(2122,1240),(1690,1240),(1690,1260)],AMBER,source='rrt',target='revalidate')
    f.path('pass-gate',[(950,1322),(895,1322)],TEAL,source='revalidate',target='gate')
    f.path('failed-hold',[(1845,1355),(1900,1355)],PURPLE,source='revalidate',target='hold')
    f.path('no-plan-hold',[(2320,1220),(2320,1260)],PURPLE,source='rrt',target='hold')
    f.path('state-feedback',[(680,1385),(680,1412),(925,1412),(925,1080),(950,1080)],PURPLE,dashed=True,source='gate',target='check')

    f.group('meaning',30,1465,2340,260,'D  What is learned, and what is solved?',
        'Training and activation terminology follow the actual implementation.',PURPLE,'#F6F4FA')
    f.card('rbf-status',55,1555,710,140,'RBF: Gaussian activation + linear output',[
        'Fixed centres / width; supervised ridge fit of W',
        'Holdout measures shape error with known endpoints'],BLUE,parent='meaning')
    f.card('ik-status',820,1555,710,140,'IK: nonlinear numerical optimization',[
        'Pose residuals + joint bounds; solved per target',
        'Simulation and native IK use different tolerances'],TEAL,parent='meaning')
    f.card('moveit-status',1585,1555,760,140,'MoveIt: geometry + sampling-based planning',[
        'Collision checking and RRTConnect; no ML activation',
        'Native Temporal end-to-end hardware acceptance pending'],AMBER,parent='meaning')
    return f

def temporal():
    f=Figure('temporal-pointcloud-detail','MASt3R pointmap + Temporal voxel occupancy',
        'Actual thin-chest checkpoint: parallel geometry and learned occupancy branches, with causal voxel memory',1900)
    f.group('backbone',30,135,2340,420,'A  Image-pair backbone and pretrained geometry',
        'Shared encoder, two decoder parameter sets. The previous frame informs the current view through cross-attention.',BLUE,'#F1F5FA')
    f.pic('rgb',ASSETS/'chest-rgb.jpg',55,225,245,138,'backbone')
    f.text('rgb-title',55,386,245,'Current + previous RGB',18,BLUE,True,'backbone')
    f.text('rgb-size',55,420,245,'320×240 → 512×384',19,MUTED,False,'backbone')
    f.text('rgb-note',55,454,245,'Project image example',17,MUTED,False,'backbone')
    f.card('encoder',355,225,405,280,'Shared ViT-L encoder',[
        '16×16 patches; 768 tokens / view',
        '24 blocks; dim 1024; 16 heads',
        'MLP: 1024 → 4096 → 1024',
        'LayerNorm + GELU',
        'Attention Softmax; RoPE100',
        'Official pretrained; frozen'],BLUE,parent='backbone',size=19)
    f.card('decoders',815,225,475,280,'Two asymmetric decoders',[
        'Projection 1024 → 768',
        '12 blocks / view; 12 heads',
        'Self-attention → cross-attention',
        'MLP: 768 → 3072 → 768; GELU',
        'Output: 768 tokens × 768 dim',
        'Only final biases + LN adapted'],BLUE,parent='backbone',size=19)
    f.card('geometry-head',1345,225,440,280,'Pretrained output heads',[
        'Restore original final bias + LN',
        'DPT: taps [0, 6, 9, 12]; ReLU',
        'CatMLP: encoder + decoder tokens',
        '1792 → 7168 → 6400',
        'Pixel shuffle 16 → 24D + confidence',
        'DPT and CatMLP are parallel heads'],BLUE,parent='backbone',size=19)
    f.card('pointmap',1840,225,505,280,'Pointmaps + matching descriptors',[
        'XYZ: direction × expm1(norm)',
        'Geometry confidence: 1 + exp(x)',
        '24D descriptor: L2 normalization',
        'Descriptor confidence: exp(x)',
        'Current Z used; s0 from t0 RGB-D',
        '24D matching features unused by B'],BLUE,parent='backbone',size=19)
    for i,(a0,b0) in enumerate([('rgb','encoder'),('encoder','decoders'),('decoders','geometry-head'),('geometry-head','pointmap')]):f.link('backbone-link-'+str(i),a0,b0,BLUE)

    f.group('voxel',30,585,2340,585,'B  Adapted tokens → voxel lifting → temporal 3D encoder / decoder',
        'Grid: 48×64×32, 12.5 mm / voxel. Memory acts on voxels; it does not feed the ViT or cross-attention.',TEAL)
    f.card('projector',55,680,410,210,'Learned token projector',[
        'Adapted final tokens from A',
        'Linear 768 → 48 → SiLU',
        'Linear 48 → 8 → Sigmoid',
        '8-channel 24×32 feature map'],TEAL,parent='voxel',size=19)
    f.card('lifting',520,680,455,210,'Calibrated voxel lifting',[
        'K + base-from-camera T',
        'D0 at t0; s0 × Zt thereafter (from A)',
        'Bilinear grid_sample; zero padding',
        'Surface-weighted feature fusion',
        'Previous-view depth is zero'],TEAL,parent='voxel',size=19)
    f.card('memory',1030,680,410,210,'Causal voxel memory',[
        '8 learned channels: current F',
        '  + gated retained history H',
        'Learned retention: 0.963631',
        '4 geometry channels: decay 0.97'],TEAL,parent='voxel',size=19)
    f.card('concat',1495,680,850,210,'Concatenate 27 channels',[
        '7 current geometry: hit, free, behind, robot, RGB',
        '8 current lifted features + 4 geometry memory',
        '8 learned temporal memory channels',
        'Observed-free evidence can clear old memory'],TEAL,parent='voxel',size=20)
    f.path('adapted-token-branch',[(1050,505),(1050,567),(15,567),(15,785),(55,785)],TEAL,source='decoders',target='projector')
    f.path('metric-depth-lifting',[(2345,450),(2385,450),(2385,672),(747,672),(747,680)],BLUE,source='pointmap',target='lifting')
    f.path('memory-recurrence',[(1440,850),(1460,850),(1460,899),(1130,899),(1130,890)],TEAL,source='memory',target='memory')
    f.link('projection-lift','projector','lifting',TEAL);f.link('lift-memory','lifting','memory',TEAL);f.link('history-concat','memory','concat',TEAL)
    f.text('conv-rule',55,920,2290,'Every hidden block: Conv3d (no bias) → GroupNorm(4) → SiLU. Downsample: MaxPool2. Upsample: nearest + skip concat.',19,TEAL,False,'voxel')
    specs=[('enc0',55,350,'Local encoder',['27 → 12; Conv 1³','48×64×32']),
           ('enc1',455,350,'Middle encoder',['Pool2; 12 → 16 → 16','24×32×16; Conv 3³']),
           ('enc2',855,350,'Deep encoder',['Pool2; 16 → 24 → 24','12×16×8; Conv 3³']),
           ('dec1',1255,350,'Middle decoder',['Up + skip: 40 → 16','24×32×16; Conv 3³']),
           ('dec0',1655,350,'Output decoder',['Up + skip: 28 → 12','48×64×32; Conv 3³']),
           ('classify',2055,290,'3-class logits',['12 → 3; Conv 1³','Logits → argmax'])]
    for key,x,w,title,lines in specs:f.card(key,x,970,w,150,title,lines,TEAL,parent='voxel',size=19)
    for a0,b0 in zip(specs,specs[1:]):f.link(a0[0]+'-to-'+b0[0],a0[0],b0[0],TEAL)
    f.path('concat-to-cnn',[(2325,890),(2325,905),(40,905),(40,1045),(55,1045)],TEAL,source='concat',target='enc0')
    f.path('middle-skip',[(630,1120),(630,1136),(1430,1136),(1430,1120)],TEAL,source='enc1',target='dec1',dashed=True)
    f.path('local-skip',[(230,1120),(230,1150),(1830,1150),(1830,1120)],TEAL,source='enc0',target='dec0',dashed=True)

    f.group('scene',30,1200,2340,285,'C  Metric scene builder: geometric support first, occupancy labels as support',
        'Classes: free / fixture / pouch. Pure labels alone neither create nor clear collision boxes.',AMBER,'#FCF7EF')
    f.card('scale',55,1290,500,160,'Geometry branch from A',[
        't0 RGB-D: s0 = median(D0 / Z0)',
        'After t0: depth proxy = s0 × predicted Z',
        'K + T → base-frame points'],BLUE,parent='scene',size=19)
    f.card('registration',610,1290,535,160,'Register + filter + retain',[
        'Align with t0 static surface; FK ownership',
        'Exclude robot / held / placed / shadows',
        'Retain occluded obstacles; 3 free updates'],AMBER,parent='scene',size=19)
    f.card('scene-boxes',1200,1290,690,160,'Point support + B labels → MoveIt boxes',[
        'Voxel: ≥3 points, or ≥2 with occupied label',
        'Component ≥10 points; 0.08 m surface patches',
        'Padding: 12.5 mm + registration error'],AMBER,parent='scene',size=19)
    f.pic('scene-example',ASSETS/'temporal-scene.png',1990,1290,270,160,'scene')
    f.link('scale-register','scale','registration',BLUE);f.link('register-box','registration','scene-boxes',AMBER);f.link('box-view','scene-boxes','scene-example',AMBER)
    f.path('class-labels',[(2200,1120),(2385,1120),(2385,1282),(1550,1282),(1550,1290)],TEAL,source='classify',target='scene-boxes')

    f.group('training',30,1515,2340,330,'D  Thin-pouch adaptation: actual saved training run',
        'RGB-D synthetic supervision. Online adapter uses t0 depth then predicted Z; equivalent RGB-only deployment validation is pending.',PURPLE,'#F6F4FA')
    f.card('trainable',55,1610,710,200,'105,348 trainable parameters',[
        'Decoder tail biases + final LN: 3,072',
        'Projector: 37,304; retention scalar: 1',
        '3D CNN: 64,971; all other backbone weights fixed',
        'Cached pre-normalization tokens used for training'],TEAL,parent='training',size=20)
    f.card('data',820,1610,690,200,'Data and optimization',[
        'Layouts: 64 train / 16 validation / 24 test',
        '64 pair + 64 chest + 24 replay sequences',
        'AdamW; LR 1.4e-4 (tail), 5.5e-4 (new modules)',
        '22 epochs; selected epoch 16; batch size 2'],PURPLE,parent='training',size=20)
    f.card('loss',1565,1610,780,200,'Supervised occupancy loss',[
        'Weighted CE [1,3,14] + 0.8 × foreground Dice loss',
        '+ 0.30 × free-space loss + 0.62 × fixture-boundary loss',
        'Cosine LR; weight decay 5e-5; gradient norm clip 3',
        'GT: fixture geometry + watertight PhysX pouch mesh'],PURPLE,parent='training',size=20)
    return f

if __name__=='__main__':
    motion().export(args.output_dir)
    temporal().export(args.output_dir)
