#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 19 05:47:47 2026

@author: pavlis
"""
import numpy as np
from scipy.stats import median_abs_deviation
from pwmigpy.ccore.gclgrid import (
    GCLgrid3d,
    GCLvectorfield3d,
    GCLscalarfield3d,
    extract_data_array,
    load_numpy_data,
)
from pwmigpy.db.database import GCLdbread, GCLdbsave
from mspasspy.ccore.utility import AntelopePf

import psutil
import os


def report_memory_use():
    """
    Simple little function to print a report of process memory use
    at a particular point in the code.
    """
    process = psutil.Process(os.getpid())
    print(f"Current memory usage: {process.memory_info().rss / 1024**2:.2f} MB")


class gridstacker_control:
    """
    Control data structure for gridstacker.

    This class in more-or-less a simple data structure holding control
    parameters that defines the mode(s) gridstacker should be run in.  It exists
    largely to simplify adding features as the application evolves.
    That is, the application is starting out bare-bones implementing
    what we found worked well with the older C++ version.   There are
    features in the older version and new ideas, however, that I hope to
    add to gridstacker.  By putting them all in this data structure it
    will allow expansion without changing the arg list to main processing
    function(s).

    Note also that because python class attributes are normally public
    a CLI tool can easily change values defined by a pf to then just
    always use the default pf from the distribution to initialzied.
    Then the tool can change attributes with arg overrides.  For that
    reason the construction is just an interface for the content of a pf
    file.
    """

    def __init__(self, pf_or_pfname="gridstacker.pf"):
        """
        Class constructor.   As the name implies pf_or_pfname can be
        either an instance of an AntelopePf object or the string
        defining a path to a pf file.  If it is a string the function
        will attempt to create an AntelopePf object from that string
        assuing it is a file name.  If that fails it will throw a
        MsPASSError exception

        Will throw a ValueError if pf_or_pfname is anything but
        an AntelopePf or string (Warning:  a pathlib object should be
        converted to a string if used to create a file name.)
        """
        if isinstance(pf_or_pfname, str):
            pf = AntelopePf(pf_or_pfname)
        elif isinstance(pf_or_pfname, AntelopePf):
            pf = pf_or_pfname
        else:
            raise ValueError(
                "gridstacker_control constructor:  illegal type for ar0 - must be a pf file name or pf object"
            )

        self.solid_angle_cutoff = pf.get_double("solid_angle_cutoff")
        # note actual cip level is med*this value
        self.clip_level = pf.get_double("clip_level")
        self.enable_source_cell_weighting = pf.get_bool("enable_cell_weighting")
        self.save_weight_data = pf.get_bool("save_weight_data")
        self.dir = pf.get_string("output_directory")
        self.azwt_power = pf.get_double("azimuthal_weighting_exponent")
        self.azwt_floor = pf.get_double("azimuthal_weighting_floor")
        self.binwt_power = pf.get_double("binned_weighting_exponent")
        self.binwt_floor = pf.get_double("binned_weighting_floor")


def count_events_by_azimuth(db, iaz) -> dict:
    """
    Count the number of events in cells with specified azimuth index.
    Counts are returned in a dictionary keyed by the distance index
    value.   To get teh total events on a particular azimuth range
    sum the values of the returned dictionary.
    :param db:  database handle with telecluster collection to be scanned.
    :param iaz: azimuth index.  If there are not data on this azimuth
      the function silently returns and ampty dictionary.

    :return:  dictionary with distance index as key and counts in that
      cell as the value.
    """
    query = {"gridcell.azimuth_index": iaz}
    result = dict()
    cursor = db.telecluster.find(query)
    for doc in cursor:
        celldoc = doc["gridcell"]
        dindex = celldoc["distance_index"]
        evlist = doc["events"]
        result[dindex] = len(evlist)
    return result


def _azimuth_of_cells(db, iaz):
    """
    RadialGrid does not store a center point for each grid cell but only
    the azimuth range.  Rounding error makes the range values slightly
    variable but here assume that variation is tiny and only return the center
    azimuth computed from the first item found.

    This is a kind of trivial function for internal use in this module.
    """
    query = {"gridcell.azimuth_index": iaz}
    doc = db.telecluster.find_one(query)
    subdoc = doc["gridcell"]
    azmin = subdoc["azimuth_minimum"]
    azmax = subdoc["azimuth_maximum"]
    return (azmin + azmax) / 2


def report_counts(db):
    """
    Internal function created only to make caller more readable.
    Prints a standard report for the azimuth_weighting method.
    """
    azindlist = db.telecluster.distinct("gridcell.azimuth_index")
    for iaz in azindlist:
        az = _azimuth_of_cells(db, iaz)
        print(f"Counts for azimuth={az} which is azimuth index={iaz}")
        print("distance_index number_events")
        counts = count_events_by_azimuth(db, iaz)
        totalevents = 0
        for k in counts:
            print(f"{k}  {counts[k]}")
            totalevents += counts[k]
        print("Total number of events on this azimuth=", totalevents)


def source_cell_weights(db, tcidlist, power=0.5, floor=0.05) -> np.ndarray:
    """
    Computes weight values for the "bin_weighting" method of gridstacker.

    Returns a vector of weights with the index defined by the counts of
    events in the "telecluster" database collection.   The index of the
    vector returned is parallel with input list `tcidlist.   i.e.
    if w is the vector returned, w[i] is the weight computed for
    data from the telecluster id defined by tcidlist[i].
    See the User Manual for the rational and form of the power
    law weighting function used to define the weights.

    :param db:  Database object containing the telecluster table to be scanned
    :param tcidlist:  vector of ObjectId valumes that are the ids of
      the telecluster associated with each migrated image.   These ids
      are used to get the number of events defined by telecluster in
      each telecluster cell.   The weights are computed with a power
      law function using those weight.
    :param power:  power coefficient of weighting function (see User Manual)
      Default is 0.5 with is optimal for Gaussian random errors in data.
    :param floor:  floor coefficient of weighting function (see User Manual)
      Computed eights smaller than this fraction of the maximum will be
      set to this lower bound value.  i.e. no relative weight will fall
      below this value.   Shoud always be a number less than 1.
      Default is 0.05.
    """
    # this could be slow but telecluster is always small and this
    # function is only run once so should not ber a concern
    weights = np.zeros(len(tcidlist))
    i = 0
    for tcid in tcidlist:
        # telecluster_id is the id of this collection
        doc = db.telecluster.find_one({"_id": tcid})
        if doc is None:
            message = "source_cell_weights:   telecluster_id={} defined in pwmig output image number {} not found in telecluster table\n".format(
                tcid, i
            )
            message += (
                "Likely error in use of options for telecluster_id use in pwstack/pwmig"
            )
            raise RuntimeError(message)
        evlist = doc["events"]
        weights[i] = float(len(evlist))  # use weights as a work space for now
        i += 1

    maxcount = np.max(weights)
    scale = 1.0 / maxcount
    weights *= (
        scale  # this scaling makes power and floor independent of total data size
    )
    for i in range(len(weights)):
        w = weights[i] ** power
        if w < floor:
            w = floor
        weights[i] = w
    return weights


def azimuth_weights(db, tcidlist, power=0.5, floor=0.05) -> np.ndarray:
    """
    This function computes azimuthal weights used for the "azimuth_weighting"
    method.

    Returns a vector of weights with the index defined by the counts of
    events in the "telecluster" database collection.   The index of the
    vector returned is parallel with input list `tcidlist.   i.e.
    if w is the vector returned, w[i] is the weight computed for
    data from the telecluster id defined by tcidlist[i].
    Duplicate weights are thus set for events within the same
    range of incident wave directions. See the User Manual
    for the rational and the form of the power law weighting function
    the function implements.

    :param db:  Database object containing the telecluster table to be scanned
    :param tcidlist:  vector of ObjectId valumes that are the ids of
      the telecluster associated with each migrated image.   These ids
      are used to get the azimuth index of each migrated image to set the
      correct weight value for each output.
    :param power:  power coefficient of weighting function (see User Manual)
      Default is 0.5 with is optimal for Gaussian random errors in data.
    :param floor:  floor coefficient of weighting function (see User Manual)
      Computed eights smaller than this fraction of the maximum will be
      set to this lower bound value.  i.e. no relative weight will fall
      below this value.   Shoud always be a number less than 1.
      Default is 0.05.
    """
    azindlist = db.telecluster.distinct("gridcell.azimuth_index")
    # holds totals for each azimuth keyed by int azimuth index
    totals = dict()
    for iaz in azindlist:
        counts = count_events_by_azimuth(db, iaz)
        this_az_total = 0
        for k in counts:
            n = counts[k]
            this_az_total += n
        totals[iaz] = this_az_total
    # fix max count
    maxcount = 0  # counts are always positive so this works as initial value
    for k in totals.keys():
        maxcount = max(maxcount, totals[k])
    azwts = dict()
    for k in totals.keys():
        wt = totals[k] / maxcount
        wt = wt**power
        if wt < floor:
            wt = floor
        azwts[k] = wt
    # now return the vector of weights for each image that is to be stacked
    # note this algorithm has all data from a common azimuth with the same
    # weight
    N = len(tcidlist)
    weights = np.zeros(N)
    for i in range(N):
        tcid = tcidlist[i]
        # telecluster_id values are the id keys for teleclustet collection
        query = {"_id": tcid}
        doc = db.telecluster.find_one(query)
        if doc is None:
            message = "azimuth_weights:   telecluster_id={} defined in pwmig output image number {} not found in telecluster table\n".format(
                tcid, i
            )
            message += (
                "Likely error in use of options for telecluster_id use in pwstack/pwmig"
            )
            raise RuntimeError(message)
        gdcell = doc["gridcell"]  # this is a subdocument
        azind = gdcell["azimuth_index"]
        # with the logic of this code this key must be present in azwts
        # so we don't test if itis valid.
        weights[i] = azwts[azind]
    return weights


def normalize_by_solid_angle(imagevolume, cutoff):
    """Return signed 3-C amplitudes and the masked inverse local exposure.

    Channel 3 always sets the geometric aperture cutoff. Matched fields
    carry the actual beam integration weight in channel 5.
    """
    if imagevolume.ndim != 4 or imagevolume.shape[-1] not in (5, 6):
        raise ValueError("Migrated images must have five or six components")
    omega = imagevolume[..., 3]
    denominator = imagevolume[..., 5] if imagevolume.shape[-1] == 6 else omega
    data = imagevolume[..., :3]
    valid = (
        np.isfinite(omega)
        & (omega > 0)
        & (omega >= cutoff)
        & np.isfinite(denominator)
        & (denominator > 0)
        & np.isfinite(data).all(axis=-1)
    )
    inverse = np.divide(1.0, denominator, out=np.zeros(omega.shape), where=valid)
    image = np.divide(
        data, denominator[..., None], out=np.zeros(data.shape), where=valid[..., None]
    )
    return image, np.ma.array(inverse, mask=~valid)


def _stack_images(images, cutoff, clip_level, recipes, verbose):
    """Read each event once and share its normalization across all recipes."""
    shape = None
    for i, field in enumerate(images):
        if shape is not None and field.shape != shape:
            raise ValueError("Migrated images must match in size and component count")
        image, inverse = normalize_by_solid_angle(field, cutoff)
        if shape is None:
            shape = field.shape
            stacks = {
                name: (np.zeros(image.shape), np.zeros(inverse.shape))
                for name in recipes
            }
        valid = ~inverse.mask
        if verbose:
            print(f"Image {i}: masked fraction {inverse.mask.mean():.3f}")
        if not valid.any():
            continue
        if np.isfinite(clip_level):
            scale = np.mean(
                [median_abs_deviation(image[..., k][valid]) for k in range(3)]
            )
            # Sparse or constant fields can have zero MAD despite real signal.
            if scale > 0:
                limit = clip_level * scale
                np.clip(image, -limit, limit, out=image)
        for name, weights in recipes.items():
            numerator, exposure = stacks[name]
            weight = valid
            if name == "illumination":
                denominator = field[..., 5] if shape[-1] == 6 else field[..., 3]
                weight = np.where(valid, denominator, 0.0)
            if weights is not None:
                weight = weight * weights[i]
            if weights is None and name != "illumination":
                numerator += image
            else:
                numerator += image * weight[..., None]
            exposure += weight
    if shape is None:
        raise ValueError("stack_data requires at least one migrated image")
    for name, (image, exposure) in stacks.items():
        live = exposure != 0
        np.divide(image, exposure[..., None], out=image, where=live[..., None])
        image[~live] = 0
        stacks[name] = image, np.ma.array(exposure, mask=~live)
    return stacks


def stack_data(
    imagelist, cutoff, clip_level, weights=None, verbose=False, *, illumination=False
):
    """Stack co-registered migrated grids, returning the image and masked weights.

    By default each live event has unit weight. With illumination=True,
    weight each normalized voxel by its local beam integration denominator.
    Optional scalar event weights multiply both numerator and denominator.
    Clipping is in event amplitude units before weighting. Use np.inf to
    disable clipping.
    """
    if weights is not None and len(imagelist) != len(weights):
        raise RuntimeError("stack_data: one weight is required per image")
    name = "illumination" if illumination else "average"
    return _stack_images(imagelist, cutoff, clip_level, {name: weights}, verbose)[name]


def apply_mask(imagedata, masker, nullvalue=0.0):
    """
    Apply the mask defined in the 3 array sumwt to the components of the
    4d array imagedata.  i.e. the mask is applied in a loop over the last
    index of imagedata.   Masked valued are set to nullvalue using the
    filled method.  Returns imagegrid with masked values set to nullvalue.
    """
    # could hard code this but this does this right
    [N1, N2, N3, NV] = imagedata.shape
    for k in range(NV):
        d = np.ma.masked_array(imagedata[:, :, :, k], mask=masker.mask)
        imagedata[:, :, :, k] = d.filled(nullvalue)
    return imagedata


def save_results(db, mastergrid, stack, sumwt, control, nametag_base, algorithm):
    """
    Save function used internally by gridstacker function.

    Saving data from this application s complicated by the fact that
    normal use expects multiple runs with different parameters.
    Furtherore, diffrent methods need unique tags to sort that result
    from other "methods".   That is handled by setting the grid "name"
    to the value of the nametag_base + "_" + the value of algorithm.
    e.g.for the "average" algorithm if nametag_base is "mydata" the
    grid name attribute will be set to "mydata_average".  Change the
    nametag_base value for different runs to avoid confusion about
    what is what.  The database will distinguish them by adding a unique
    ObjectId string for each saved document.

    If the control structure attribute `save_weight_data`
    (defined in parameter file) is set True the 3d array of
    weights will be aved with the tag "_sumewt" inserted in the
    name attribute.  The weight array is useful to visuallize
    potential coverage artifacts created by events with incomplete
    receiver coverage.

    :param db:   instance of MsPASS Database to save data.
    :param mastergrid: 3d template grid used to construct the stack output.
    :param stack:  4d stack computed by algorithm defined by alorithm argument
    :param sumwt:   sum of weights 3d array.  This is assumed to be a
      numpy masked array with the mask set for grid points with no data.
      Tha mask is transferred stack to guaranteed undefined data are set
      to zeros.
    :param control:  special control structure created from AntelopePf.
       i.e. it is an instance of a gridstacker_control object defined
       in this module
    :param nametag_base:  base string used to create unique name tags
      (see above for details)
    :param algorithm: name of the algorithm that created the stack to
      be saved.  The name is not tested for consistency with the
      options supported by gridstacker because the function is
      expected to be used only for internal use when called from
      gridstacker.
    """
    gclstack = GCLvectorfield3d(mastergrid, 3)
    gclstack.name = nametag_base + "_" + algorithm
    stack = apply_mask(stack, sumwt)
    gclstack = load_numpy_data(gclstack, stack)
    GCLdbsave(db, gclstack, dir=control.dir)
    if control.save_weight_data:
        gclsumwt = GCLscalarfield3d(mastergrid)
        # Reserve -1 for cells with no valid illumination.
        gclsumwt = load_numpy_data(gclsumwt, sumwt.filled(-1.0))
        gclsumwt.name = nametag_base + "_sumwt_" + algorithm
        GCLdbsave(db, gclsumwt, dir=control.dir)


def gridstacker(
    doclist_or_cursor,
    db,
    control=None,
    methods=["average", "azimuth_weighting", "bin_weighting"],
    output_base_name="stack",
    pfname="gridstacker.pf",
    verbose=False,
):
    """
    Driver function to do the stack phase of prestack migration with pwmig.

    Stream co-registered event volumes through all requested methods.
    The default methods are equal event averaging, azimuth weighting and
    source bin weighting. The opt-in "illumination" method pools angular
    integrals across events. For signed numerators N and local integration
    weights D it returns sum(N)/sum(D) when clipping is inactive. This
    favors well-sampled voxels and can favor densely sampled directions.
    It requires no telecluster metadata. The saved weight is sum(D).
    All methods reject cells below the solid angle cutoff before stacking.

    :param doclist_or_cursor: list of python dictionaries used to define the grids
      to be stacked.  The recommended use is to pass this arg as a list of
      documents retrieved from the GCLfielddata collection but it should
      work if you pass this as a MongoDB command cursor (output of find).
      The list is tiny compared to size of any expected image volume so
      use of a list instead of cursor is wise to reduce the chances of
      a cursor timeout.  A list is preferred to a cursor as the function
      may hold the cursor unnecessarily tying up a MongoDB server connection.
    :param db: instance of mspasspy.db.Database with
      pwmig data stored in the GCLfield collection.   Note this function
      is currently serial so we use the regular client.
    :param control:  instance of gridstacker_control defined in this module.
      It is a data structure containing the control parameters for this
      algorithm.  If set None (default) the pfname argument is used to
      attempt to construct this data structure (object) from the pf
      file defined by pfname.
    :param methods:  list of keywords defining which algorithm(s) to run.
      Choose from "average", "azimuth_weighting", "bin_weighting" and
      "illumination". Unknown names are skipped with a warning.
    :param output_base_name:   is used as a prefix for the name tag
      generated for the outputs.  That is, it is the prefix for the name
      atribute of the GCLfield objects holding the stack and (optionally)
      the scalar sum of the selected weights.
    :param pfname:  file name of "pf-file" containing control parameters
      to drive this function.   Contents are loaded into a
      gridstacker_control object defined at the top of this module.
      Default is "gridstacker.pf" and assumes a file by that name exists
      in the current directory and has the set of required parameters.
    """
    if control is None:
        control = gridstacker_control(pfname)
    recipes = {}
    for name in methods:
        if name in ("average", "illumination", "azimuth_weighting", "bin_weighting"):
            recipes[name] = None
        else:
            print("Unsupported key specified for method arg=", name)
    if not recipes:
        return
    docs = list(doclist_or_cursor)
    if not docs:
        raise ValueError("gridstacker requires at least one migrated image")
    if "azimuth_weighting" in recipes or "bin_weighting" in recipes:
        for i, doc in enumerate(docs):
            if "telecluster_id" not in doc:
                raise ValueError(f"gridstacker: document {i} is missing telecluster_id")
        xref = [doc["telecluster_id"] for doc in docs]
        if "azimuth_weighting" in recipes:
            recipes["azimuth_weighting"] = azimuth_weights(
                db, xref, control.azwt_power, control.azwt_floor
            )
        if "bin_weighting" in recipes:
            recipes["bin_weighting"] = source_cell_weights(
                db, xref, control.binwt_power, control.binwt_floor
            )

    mastergrid = None

    def images():
        nonlocal mastergrid
        weighting_mode = None
        for doc in docs:
            mode = doc.get("pwmig_weighting_mode")
            if mode is not None:
                if weighting_mode is not None and mode != weighting_mode:
                    raise ValueError("Cannot stack migrated images with different weighting modes")
                weighting_mode = mode
            field = GCLdbread(db, doc)
            if mastergrid is None:
                mastergrid = GCLgrid3d(field)
            elif not mastergrid.same_coordinates(field):
                raise ValueError("Cannot stack migrated images with different grid coordinates")
            yield extract_data_array(field)

    stacks = _stack_images(
        images(), control.solid_angle_cutoff, control.clip_level, recipes, verbose
    )
    for name, (stack, sumwt) in stacks.items():
        save_results(db, mastergrid, stack, sumwt, control, output_base_name, name)
