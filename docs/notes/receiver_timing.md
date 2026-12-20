# Incident P timing in plane-wave migration

For a conversion at x and a receiver at r, the RF lag is

    lag(x, r) = T_S(x → r) + T_P(x) − T_P(r).

A reference at the bottom of the P grid uses a horizontal plane-wave
correction between the two ray bases. This approximation is sensitive to
spatially varying slowness, particularly if the bases are at different
depths. A second option specifies direct P arrival time at every padded
surface node. Each incident ray is assigned its surface arrival minus
the traced time back down to x. Interpolate that field on the S ray and
subtract the surface arrival at r. An extra plane-wave correction here
would count lateral phase twice. A common time offset cancels.

## Event processing

With a compatible 1-D IASP91 model and P-relative input data, use

```python
from pwmigpy.pwmig.pwmig import migrate_event

image = migrate_event(
    mspass_client, dbname, sid, pf, output_image_name,
    receiver_timing=True,
)
```

The default keeps the bottom reference. The optional path uses the
earliest P or Pdiff for both incident slowness and surface times. It
rejects missing arrivals and 3-D perturbation models. It does not switch
to PP or PKP to fill a gap. Check for phase triplications, model
consistency and sufficient padding before interpreting depth. Rays in
the padding still use nearest-edge slowness. Building the surface table
adds one TauP query per padded node. The timed grid owns a copy and can
be serialized for distributed component migration.

## Direct use

For an existing incident grid from ComputeIncidentWaveRaygrid, supply
a finite time array in seconds of shape (incident.n1, incident.n2).
Include both borders. Coordinates are available in radians at
incident.lat(i, j, incident.n3 - 1) and incident.lon(i, j, incident.n3 - 1).
The table and the slowness matrix must describe the same incident branch.
Use the original grid and control metadata for the corresponding event.

```python
from pwmigpy.ccore.pwmigcore import ReceiverTimedPGrid, migrate_component

timed = ReceiverTimedPGrid(incident, arrivals)
ray = timed.migrate(data, parent, s_grid, us3d, vp, vs, control)
volume = migrate_component(ensemble, parent, timed, svm, us3d, vp, vs, control)
```

Check ray.live and ray.elog before using a result. Check volume.elog and
compare path coverage between runs. The new convention changes the P
time reference only. Finite aperture, noncentral slowness branches,
velocity error, and RF processing can all affect image peaks. Validate
with independent synthetic controls before assigning an absolute depth.
