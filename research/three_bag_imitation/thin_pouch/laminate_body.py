"""Freely moving spring-linked pouch with a continuous printed skin in PhysX."""
import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from pxr import Gf,PhysxSchema,UsdGeom,UsdPhysics,UsdShade,Vt
from semirigid_pouch import exterior
from fish_display import visual

BANDS=7
EDGES=np.linspace(-.084,.084,BANDS+1)
CENTRES=(EDGES[1:]+EDGES[:-1])/2
LENGTH=float(EDGES[1]-EDGES[0])


def hull_for_patch(front, back, centre):
    points = np.unique(np.vstack((front.reshape(-1, 3), back.reshape(-1, 3))), axis=0)
    hull = ConvexHull(points)
    tri = hull.simplices.copy()
    normals = np.cross(points[tri[:,1]] - points[tri[:,0]], points[tri[:,2]] - points[tri[:,0]])
    flip = np.einsum('ij,ij->i', normals, hull.equations[:,:3]) < 0
    tri[flip] = tri[flip][:,[0,2,1]]
    return points - [0,0,centre], tri, hull.volume


def shell_parts(spec):
    skin, _, _ = exterior(spec)
    _, front, back = exterior(spec, ny=32, nz=BANDS*4)
    # A single convex hull bridges the crown and makes the flat film edge
    # falsely grippable. Give every spring-linked band a compound collider.
    parts = []
    for i, centre in enumerate(CENTRES):
        rows = [4*i, 4*i+4]
        if i in (0, BANDS-1):
            rows.insert(1, 4*i + (1 if i == 0 else 3))
        strips = []
        for begin, end in zip(rows, rows[1:]):
            for lo, hi in ((0,2), (2,6), (6,26), (26,30), (30,32)):
                section = np.s_[begin:end+1, lo:hi+1]
                strips.append(hull_for_patch(front[section], back[section], centre))
        parts.append(strips)
    return skin, parts


class Laminate:
    def __init__(self,stage,name,spec,pos,rot,prepared,insert=True):
        self.name=name
        self.rest,parts=prepared
        surfaces = [np.unique(np.vstack([patch[0] for patch in band]), axis=0) for band in parts]
        self.local = np.vstack(surfaces)
        self.band_ids = np.repeat(np.arange(BANDS), [len(points) for points in surfaces])
        self.root='/World/'+name
        UsdGeom.Xform.Define(stage,self.root)
        self.mesh=visual(stage,self.root+'/Film')
        self.skin_weight=np.clip((self.rest[:,2]-CENTRES[0])/LENGTH,0,BANDS-1)
        mat=UsdShade.Material.Define(stage,self.root+'/FilmMaterial')
        friction=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        friction.CreateStaticFrictionAttr(spec['friction'])
        friction.CreateDynamicFrictionAttr(.8*spec['friction'])
        friction.CreateRestitutionAttr(0.)
        self.band_paths=[]
        self.spring_Nm_per_rad=[]
        volumes = [sum(patch[2] for patch in band) for band in parts]
        volume = sum(volumes)
        _,f,b=exterior(spec,ny=20,nz=28)
        for i, band in enumerate(parts):
            path=self.root+'/Band'+str(i)
            body=UsdGeom.Xform.Define(stage,path)
            body.AddTranslateOp().Set(Gf.Vec3d(*(pos+rot.apply([0,0,CENTRES[i]]))))
            x,y,z,w=rot.as_quat();body.AddOrientOp().Set(Gf.Quatf(w,x,y,z))
            rb=PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            rb.CreateSleepThresholdAttr(0.)
            rb.CreateSolverPositionIterationCountAttr(32)
            rb.CreateSolverVelocityIterationCountAttr(8)
            UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(spec['mass_kg']*volumes[i]/volume)
            PhysxSchema.PhysxContactReportAPI.Apply(body.GetPrim()).CreateThresholdAttr(0.)
            for j, (local, tri, _) in enumerate(band):
                mesh=UsdGeom.Mesh.Define(stage,path+f'/Collision{j}')
                mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
                mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tri),3,np.int32)))
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tri.astype(np.int32).ravel()))
                mesh.CreateVisibilityAttr('invisible')
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
                collision=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
                collision.CreateContactOffsetAttr(.0006);collision.CreateRestOffsetAttr(0.)
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat,UsdShade.Tokens.strongerThanDescendants,'physics')
            self.band_paths.append(path)
            if i:
                joint=UsdPhysics.RevoluteJoint.Define(stage,self.root+'/Fold'+str(i))
                joint.CreateBody0Rel().SetTargets([self.band_paths[i-1]])
                joint.CreateBody1Rel().SetTargets([path]);joint.CreateAxisAttr('Y')
                joint.CreateLocalPos0Attr(Gf.Vec3f(0,0,LENGTH/2))
                joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,-LENGTH/2))
                joint.CreateLowerLimitAttr(-55.);joint.CreateUpperLimitAttr(55.)
                # Effective EI of the filled section and optional insert at the fold.
                zcut=EDGES[i]
                section=int(np.argmin(abs(f[:,0,2]-zcut)))
                h=b[section,:,0]-f[section,:,0]
                EI=spec['fill_modulus_pa']*float(np.trapz(h**3/12,x=-f[section,:,1]))
                if insert and abs(zcut)<.5*spec['insert_length_m']:
                    EI+=spec['insert_rigidity_Nm']*spec['insert_width_m']
                stiffness=EI/LENGTH
                self.spring_Nm_per_rad.append(stiffness)
                segment_inertia=(spec['mass_kg']/BANDS)*LENGTH**2/12
                damping=.7*np.sqrt(stiffness*segment_inertia)
                drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular')
                drive.CreateTypeAttr('force');drive.CreateTargetPositionAttr(0.)
                drive.CreateStiffnessAttr(stiffness*np.pi/180)
                drive.CreateDampingAttr(damping*np.pi/180)
        self.update_visual(np.stack([pos+rot.apply([0,0,c]) for c in CENTRES]),
                           np.repeat(rot.as_matrix()[None],BANDS,axis=0))

    def initialize(self,physics):
        self.view=physics.create_rigid_body_view(self.root+'/Band*')
        if self.view.count!=BANDS:raise RuntimeError('Missing dynamic laminate bands')

    def state(self):
        pose=self.view.get_transforms().cpu().numpy()
        return pose[:,:3],Rotation.from_quat(pose[:,3:]).as_matrix()

    def release_at(self,position,rotation):
        p=np.stack([position+rotation.apply([0,0,c]) for c in CENTRES])
        q=np.repeat(rotation.as_quat()[None],BANDS,axis=0)
        indices=torch.arange(BANDS,dtype=torch.int32,device='cpu')
        self.view.set_transforms(torch.tensor(np.c_[p,q],device='cpu',dtype=torch.float32),indices)
        self.view.set_velocities(torch.zeros((BANDS,6),device='cpu'),indices)

    def boundary(self,p,R):
        return np.einsum('vij,vj->vi',R[self.band_ids],self.local)+p[self.band_ids]

    def update_visual(self,p,R):
        lower=np.floor(self.skin_weight).astype(int)
        upper=np.minimum(BANDS-1,lower+1)
        def deform(ids):
            local=self.rest.copy();local[:,2]-=CENTRES[ids]
            return np.einsum('vij,vj->vi',R[ids],local)+p[ids]
        t=(self.skin_weight-lower)[:,None]
        pts=(1-t)*deform(lower)+t*deform(upper)
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        self.mesh.CreateExtentAttr().Set([Gf.Vec3f(*pts.min(0)),Gf.Vec3f(*pts.max(0))])
        return pts
