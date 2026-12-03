"""A printed, filled FEM pouch with equivalent film-and-board bending rigidity in Isaac Sim 4.5."""
from itertools import permutations

import numpy as np
from omni.physx.scripts import deformableUtils, physicsUtils
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt


from fish_display import visual
from fish_geometry import shell


def sample_material(seed):
    rng = np.random.default_rng(seed)
    return dict(seed=int(seed), mass_kg=float(rng.uniform(.045,.060)),
                fill_modulus_pa=float(rng.uniform(23000,45000)),
                insert_rigidity_Nm=float(rng.uniform(.0118,.0409)),
                insert_width_m=.088, insert_length_m=.132,
                friction=float(rng.uniform(.34,.66)), fill_poisson=.32,
                filled_thickness_m=float(rng.uniform(.012,.016)),
                seal_width_m=float(rng.uniform(.004,.007)),
                sealed_thickness_m=float(rng.uniform(.00045,.00085)))


def exterior(material,ny=32,nz=44):
    """Wide faces over the insert, tapered shoulders and sealed film around the filling."""
    _,_,_,_,front,back=shell(ny=ny,nz=nz)
    mid=(front+back)*.5
    u,v=np.meshgrid(np.linspace(0,1,ny+1),np.linspace(0,1,nz+1))
    # Model the welded margin in metres. Fill tapers across the shoulders
    # before reaching the empty film. Values are simulation priors.
    edge=np.minimum(.118*np.minimum(u,1-u), .168*np.minimum(v,1-v))
    shoulder=np.clip((edge-material['seal_width_m'])/.018,0,1)
    shoulder=shoulder**2*(3-2*shoulder)
    centre=np.maximum(np.sin(np.pi*u)*np.sin(np.pi*v),0.)
    weld=material['sealed_thickness_m']*np.clip(edge/.001,0,1)
    half=.5*(weld+(material['filled_thickness_m']-weld)*shoulder*(.72+.28*centre))
    wave=.00055*shoulder*centre*np.sin(23*u+10*v)
    front=mid.copy();back=mid.copy()
    front[...,0]-=half+wave
    back[...,0]+=half-wave
    pts=np.concatenate([front.reshape(-1,3),back[1:-1,1:-1].reshape(-1,3)])
    return pts,front,back


def collision_lattice(material):
    _,front,back=exterior(material,ny=10,nz=18)
    mid=(front+back)*.5
    # The rendered film weld is thin. Rounded 5 mm numerical seam thickness
    # avoids nearly zero-volume elements where the standing seam meets the shelf.
    half=np.maximum(.5*(back[:,:,0]-front[:,:,0]),.0025)
    lattice=np.repeat(mid[None],3,axis=0)
    lattice[...,0]+=np.linspace(-1.,1.,3)[:,None,None]*half
    return lattice


def topology(lattice):
    """Six oriented tets per physical hexahedron, with consistent face diagonals."""
    points = lattice.reshape(-1,3)
    grid = np.arange(len(points)).reshape(lattice.shape[:-1])
    cells = np.indices(np.array(grid.shape)-1).reshape(3,-1).T
    axes = np.eye(3,dtype=int)
    tets = []
    for a,b,c in permutations(range(3)):
        tets.append(np.stack([grid[tuple((cells+s).T)] for s in
                              (0,axes[a],axes[a]+axes[b],np.ones(3,dtype=int))], axis=-1))
    tets = np.concatenate(tets)
    q = points[tets]
    negative = np.linalg.det(q[:,1:]-q[:,:1]) < 0
    tets[negative] = tets[negative][:,[0,2,1,3]]
    return points, tets


def deform(stage, mesh, lattice, material, modulus, poisson, friction, mass):
    pts, tets = topology(lattice)
    coords = [Gf.Vec3f(*p) for p in pts]
    indices = tets.flatten().tolist()
    if not deformableUtils.add_physx_deformable_body(
        stage, mesh.GetPath(), collision_rest_points=coords, collision_indices=indices,
        simulation_rest_points=coords, simulation_indices=indices,
        solver_position_iteration_count=96, vertex_velocity_damping=1.3, self_collision=False,
        settling_threshold=0., sleep_threshold=0.):
        raise RuntimeError(f"Could not register {mesh.GetPath()}")
    tetra=pts[tets]
    rest_volume=float(np.sum(np.abs(np.linalg.det(tetra[:,1:]-tetra[:,:1])))/6.)
    deformableUtils.add_deformable_body_material(stage, material, youngs_modulus=modulus,
        density=mass/rest_volume,
        poissons_ratio=poisson, dynamic_friction=friction, damping_scale=.2, elasticity_damping=.012)
    physicsUtils.add_physics_material_to_prim(stage, mesh.GetPrim(), material)
    UsdPhysics.MassAPI.Apply(mesh.GetPrim()).CreateMassAttr(mass)
    cp = PhysxSchema.PhysxCollisionAPI(mesh.GetPrim())
    cp.CreateContactOffsetAttr(.0008)
    cp.CreateRestOffsetAttr(0.)


def pouch(stage, path, position, rotation, material, reinforced=True):
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(Gf.Vec3d(*position))
    x,y,z,w = rotation.as_quat()
    root.AddOrientOp().Set(Gf.Quatf(w,x,y,z))
    outer = visual(stage, path+"/PrintedPouch")
    skin,_,_=exterior(material)
    outer.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(skin.astype(np.float32)))
    _,front,back=exterior(material,ny=10,nz=18)
    lattice=collision_lattice(material)
    mid=(front+back)*.5
    # Match the linear centre-load compliance of a beam with a board insert
    # inside the filled section to one homogeneous solid of this same shape.
    # Thickness is integrated across each section using the parallel-axis rule.
    h = back[:,:,0]-front[:,:,0]
    y = -mid[:,:,1]
    area = np.trapz(h,x=y,axis=1)
    neutral = np.trapz(h*mid[:,:,0],x=y,axis=1)/np.maximum(area,1.e-12)
    inertia = np.trapz(h**3/12+h*(mid[:,:,0]-neutral[:,None])**2,x=y,axis=1)
    z = mid[:,0,2]
    weights = np.maximum(.054-abs(z),0.)**2
    keep = weights>0
    bare = material['fill_modulus_pa']*inertia[keep]
    board_EI = material['insert_width_m']*material['insert_rigidity_Nm']
    reinforced_EI = bare+np.where(abs(z[keep])<material['insert_length_m']/2,board_EI,0.)
    effective = np.sum(weights[keep]/inertia[keep])/np.sum(weights[keep]/reinforced_EI)
    modulus = float(effective) if reinforced else material['fill_modulus_pa']
    deform(stage, outer, lattice, path+"/CompositeMaterial", modulus,material['fill_poisson'],
           material['friction'],material['mass_kg'])
    return str(outer.GetPath()),modulus
