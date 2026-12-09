"""Textured LibHand and sleeve with kinematic PhysX collision geometry."""
import gzip

import cv2
import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt


def obj_mesh(asset):
    points=[]; normals=[]; uv=[]; triangles=[]; dark=[]
    material='skin'
    obj=asset/'hand.obj'
    with (obj.open() if obj.exists() else gzip.open(asset/'hand.obj.gz','rt')) as stream:
        for line in stream:
            tokens=line.split()
            if not tokens: continue
            kind=tokens[0]
            if kind=='v': points.append([float(v) for v in tokens[1:4]])
            elif kind=='vn': normals.append([float(v) for v in tokens[1:4]])
            elif kind=='vt': uv.append([float(v) for v in tokens[1:3]])
            elif kind=='usemtl': material=tokens[1]
            elif kind=='f':
                if material=='blackness': dark.append(len(triangles))
                triangles.append([int(v.split('/')[0])-1 for v in tokens[1:]])
    return np.array(points),np.array(normals),np.array(uv),np.asarray(triangles,np.int32),dark


def surface(stage,path,texture,roughness=.65):
    mat=UsdShade.Material.Define(stage,path)
    shade=UsdShade.Shader.Define(stage,path+'/surface');shade.CreateIdAttr('UsdPreviewSurface')
    shade.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    uv=UsdShade.Shader.Define(stage,path+'/coord');uv.CreateIdAttr('UsdPrimvarReader_float2')
    uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    tex=UsdShade.Shader.Define(stage,path+'/texture');tex.CreateIdAttr('UsdUVTexture')
    tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
    tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
    shade.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
    mat.CreateSurfaceOutput().ConnectToSource(shade.ConnectableAPI(),'surface')
    return mat


def make_hand(stage, asset, output, scale, rotation, parked):
    output.mkdir(parents=True, exist_ok=True)
    p,n,uv,tri,dark=obj_mesh(asset)
    vertices=(p*scale)@rotation.T
    root=UsdGeom.Xform.Define(stage,'/World/VisitorHand')
    op=root.AddTranslateOp(); op.Set(Gf.Vec3d(*parked))
    mesh=UsdGeom.Mesh.Define(stage,'/World/VisitorHand/Skin')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices,np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri),3,np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tri.flatten()))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(n@rotation.T,np.float32)))
    mesh.SetNormalsInterpolation('vertex');mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    st=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex')
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(surface(stage,'/World/Looks/Skin',asset/'hand_texture.png',.55))
    # PhysX uses the conservative hull; the evaluation additionally checks the geometry of individual fingers.
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    # A tapered, fabric-covered forearm joins the scanned wrist and continues out of view during the reach.
    sleeve_pts=[];sleeve_uv=[];faces=[]
    sides=32
    for k,x in enumerate(np.linspace(.072,.49,26)):
        t=k/25.; cuff=x<.112
        fold=.0015*np.sin(k*2.4) if not cuff else .0008*np.cos(k*3.)
        for j in range(sides+1):
            phi=2*np.pi*j/sides
            ry=.036+.027*t+fold;rz=.031+.025*t+fold
            sleeve_pts.append([x, -.004+ry*np.cos(phi), -.003+rz*np.sin(phi)])
            sleeve_uv.append([j/sides,t])
            if k and j:
                i=k*(sides+1)+j
                faces.extend([[i-sides-2,i-1,i],[i-sides-2,i,i-sides-1]])
    for a in range(1,sides-1):
        faces.append([0,a,a+1]); faces.append([25*(sides+1),25*(sides+1)+a+1,25*(sides+1)+a])
    cloth=np.asarray(sleeve_pts)@rotation.T;faces=np.asarray(faces,np.int32)
    sleeve=UsdGeom.Mesh.Define(stage,'/World/VisitorHand/Sleeve')
    sleeve.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(cloth.astype(np.float32)))
    sleeve.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces),3,np.int32)))
    sleeve.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.flatten()))
    sleeve.CreateSubdivisionSchemeAttr('none');sleeve.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(sleeve).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(np.asarray(sleeve_uv,np.float32)))
    y,x=np.mgrid[:384,:384]
    weave=3.5*np.cos(x*1.5+y*.7)+3*np.sin(y*1.8)+2*np.sin(x*.19-y*.15)
    fabric=np.clip(np.array([95,77,57])+weave[:,:,None],0,255).astype('uint8')
    cv2.imwrite(str(output/'sleeve.png'),fabric)
    UsdShade.MaterialBindingAPI.Apply(sleeve.GetPrim()).Bind(surface(stage,'/World/Looks/WovenCotton',output/'sleeve.png',.92))
    UsdPhysics.CollisionAPI.Apply(sleeve.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(sleeve.GetPrim()).CreateApproximationAttr('convexHull')
    np.savez_compressed(output/'hand_geometry.npz',vertices=np.vstack([vertices,cloth]),faces=np.vstack([tri,faces+len(vertices)]))
    rb=UsdPhysics.RigidBodyAPI.Apply(root.GetPrim());rb.CreateKinematicEnabledAttr(True)
    PhysxSchema.PhysxContactReportAPI.Apply(root.GetPrim()).CreateThresholdAttr(0.)
    return op
