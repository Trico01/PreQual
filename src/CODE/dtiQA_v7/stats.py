# PreQual: Statistics
# Leon Cai and Qi Yang
# MASI Lab
# Vanderbilt University

# Set Up

import os
import itertools

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.io import loadmat

import utils
from vars import SHARED_VARS

# Define Statistics Functions

def chisq_mask(dwi_file, bvals_file, mask_file, stats_dir):

    temp_dir = utils.make_dir(stats_dir, 'TEMP')

    dwi_prefix = utils.get_prefix(dwi_file)

    print('GENERATING CHI-SQUARED MASK (ERODED BRAIN MASK WITHOUT CSF) ON {}'.format(dwi_prefix))

    dwi_img, dwi_aff, _ = utils.load_nii(dwi_file, ndim=4)
    bvals = utils.load_txt(bvals_file, txt_type='bvals')
    mask_img, mask_aff, _ = utils.load_nii(mask_file, dtype='bool', ndim=3)

    bvals_unique = np.unique(bvals[bvals!=0])
    csf_img = np.zeros(mask_img.shape)

    for i in range(len(bvals_unique)):

        # Grab unique bval volumes and find mean in time, then filter out background of unique meaned dwi

        dwi_unique_img = dwi_img[:, :, :, bvals == bvals_unique[i]]
        dwi_unique_mean_img = np.nanmean(dwi_unique_img, axis=3)
        dwi_unique_mean_img[np.logical_not(mask_img)] = 0

        # Save filtered unique meaned dwi

        dwi_unique_mean_file = os.path.join(temp_dir, '{}_b{}_mean.nii.gz'.format(dwi_prefix, bvals_unique[i]))
        utils.save_nii(dwi_unique_mean_img, dwi_aff, dwi_unique_mean_file)

        # Run FSL's FAST to isolate CSF

        fast_basename = os.path.join(temp_dir, '{}_b{}_fast'.format(dwi_prefix, bvals_unique[i]))
        csf_file = os.path.join(temp_dir, '{}_pve_0.nii.gz'.format(fast_basename))
        fast_cmd = 'fast -o {} -v {}'.format(fast_basename, dwi_unique_mean_file)
        utils.run_cmd(fast_cmd)

        # Calculate sum CSF probability

        csf_img = csf_img + nib.load(csf_file).get_data()

    # Calculate average CSF probability, call it positive if > 15%

    csf_img = csf_img / len(bvals_unique) > 0.15

    # Stats mask = brain without CSF

    chisq_mask_file = os.path.join(stats_dir, 'chisq_mask.nii.gz') # name it chisq_mask.nii.gz in the STATS directory
    chisq_mask_img = np.logical_and(_erode_mask(mask_img), np.logical_not(csf_img))
    utils.save_nii(chisq_mask_img, mask_aff, chisq_mask_file, dtype='int')

    # Clean Up

    print('CLEANING UP TEMP DIRECTORY')
    utils.remove_dir(temp_dir)

    return chisq_mask_file

def chisq(dwi_file, dwi_recon_file, chisq_mask_file, stats_dir):

    print('PERFORMING CHI QUARED ANALYSIS ON TENSOR-RECONSTRUCTED SIGNAL')

    # Load data and prep outputs

    dwi_img, _, _ = utils.load_nii(dwi_file, ndim=4)
    dwi_recon_img, _, _ = utils.load_nii(dwi_recon_file, ndim=4)
    chisq_mask_img, _, _ = utils.load_nii(chisq_mask_file, dtype='bool', ndim=3)

    num_slices = dwi_img.shape[2]
    num_vols = dwi_img.shape[3]

    chisq_matrix = np.zeros((num_slices, num_vols))

    # Perform slice-modified pixel chisquared analysis

    for i in range(num_slices):

        for j in range(num_vols):

            dwi_slice = dwi_img[:, :, i, j]
            dwi_slice[np.logical_not(chisq_mask_img[:, :, i])] = 0

            fit_slice = dwi_recon_img[:, :, i, j]
            fit_slice[np.logical_not(chisq_mask_img[:, :, i])] = 0

            ss_error = np.nansum(np.square(dwi_slice - fit_slice)) # sum squared error
            ss_slice = np.nansum(np.square(dwi_slice)) # sum squared slice

            if ss_slice == 0: # all NaN slice
                chisq = np.nan
            else:
                chisq = ss_error / ss_slice # because reported as a ratio, should be larger for larger bvals (b/c they have lower image intensities so ss_slice will be smaller)

            chisq_matrix[i, j] = chisq

    # Save values

    chisq_matrix_file = os.path.join(stats_dir, 'chisq_matrix.txt')
    utils.save_txt(chisq_matrix, chisq_matrix_file)

    return chisq_matrix_file

def motion(eddy_dir, stats_dir):

    # Load motion data

    eddy_params_file = os.path.join(eddy_dir, 'eddy_results.eddy_parameters')
    eddy_rms_file = os.path.join(eddy_dir, 'eddy_results.eddy_movement_rms')

    eddy_params = utils.load_txt(eddy_params_file)
    eddy_rms = utils.load_txt(eddy_rms_file)

    # Calculate movement metrics

    rotations = eddy_params[:, 3:6] / np.pi * 180
    avg_rotations = np.nanmean(rotations, axis=0)

    translations = eddy_params[:, 0:3]
    avg_translations = np.nanmean(translations, axis=0)

    abs_displacement = eddy_rms[:, 0]
    avg_abs_displacement = np.array([np.nanmean(abs_displacement)])
    rel_displacement = eddy_rms[:, 1]
    avg_rel_displacement = np.array([np.nanmean(rel_displacement)])

    # Save to dictionary

    motion_dict = {
        'rotations': rotations,
        'translations': translations,
        'abs_displacement': abs_displacement,
        'rel_displacement': rel_displacement,
        'eddy_avg_rotations': avg_rotations,
        'eddy_avg_translations': avg_translations,
        'eddy_avg_abs_displacement': avg_abs_displacement,
        'eddy_avg_rel_displacement': avg_rel_displacement
    }

    # Write to file

    for key in motion_dict:
        if key[0:8] == 'eddy_avg':
            motion_file = os.path.join(stats_dir, '{}.txt'.format(key))
            utils.save_txt(motion_dict[key], motion_file)

    # Format for consolidated dictionary (XNAT)

    stats_out_list = [
        'eddy_avg_rotations_x,{}'.format(avg_rotations[0]),
        'eddy_avg_rotations_y,{}'.format(avg_rotations[1]),
        'eddy_avg_rotations_z,{}'.format(avg_rotations[2]),
        'eddy_avg_translations_x,{}'.format(avg_translations[0]),
        'eddy_avg_translations_y,{}'.format(avg_translations[1]),
        'eddy_avg_translations_z,{}'.format(avg_translations[2]),
        'eddy_avg_abs_displacement,{}'.format(avg_abs_displacement[0]),
        'eddy_avg_rel_displacement,{}'.format(avg_rel_displacement[0])
    ]

    return motion_dict, stats_out_list

def cnr(dwi_file, bvals_file, mask_file, eddy_dir, stats_dir, shells=[]):

    # Load CNR data

    bvals = utils.load_txt(bvals_file, txt_type='bvals')
    bvals_unique = np.sort(np.unique(bvals))
    eddy_cnr_file = os.path.join(eddy_dir, 'eddy_results.eddy_cnr_maps.nii.gz')
    eddy_cnr_img, _, _ = utils.load_nii(eddy_cnr_file, ndim=4)
    mask_img, _, _ = utils.load_nii(mask_file, dtype='bool', ndim=3)

    # Check that the number of shells in eddy CNR output and bvals are the same

    cnr_warning_str = ''

    if not len(bvals_unique) == eddy_cnr_img.shape[3]:
        print('NUMBER OF UNIQUE B-VALUES AFTER PREPROCESSING IS NOT EQUAL TO THE NUMBER OF SHELLS DETERMINED BY EDDY. {} FOR SHELL-WISE SNR/CNR ANALYSIS.'.format('ATTEMPTING TO ROUND B-VALUES TO NEAREST 100' if len(shells) == 0 else 'MATCHING B-VALUES TO NEAREST SUPPLIED SHELL'))
        bvals_rounded = []
        for bval in bvals:
            if len(shells) > 0:
                bvals_rounded.append(utils.nearest(bval, shells))
            else:
                bvals_rounded.append(utils.round(bval, 100))
        bvals_unique = np.sort(np.unique(bvals_rounded))
        bvals = bvals_rounded # will need to return bvals "shelled" for visualization of the volumes to match the SNR/CNR shells
        cnr_warning_str = 'For SNR/CNR analysis, the number of unique b-values after preprocessing was not equal to the number of shells determined by eddy. B-values were {} for analysis in an attempt to match eddy.'.format('rounded to the nearest 100' if len(shells) == 0 else 'matched to nearest supplied shell')
    
    if not len(bvals_unique) == eddy_cnr_img.shape[3]:
        raise utils.DTIQAError('NUMBER OF UNIQUE B-VALUES AFTER PREPROCESSING AND ROUNDING TO NEAREST 100 IS NOT EQUAL TO THE NUMBER OF SHELLS DETERMINED BY EDDY. PLEASE ENSURE YOUR DATA IS PROPERLY SHELLED. EXITING.')

    # Calculate SNR/CNR

    cnr_dict = {}
    cnrs = []
    for i in range(len(bvals_unique)):
        eddy_cnr_vol = eddy_cnr_img[..., i]
        if np.sum(eddy_cnr_vol) == 0:
            cnr = np.nan
        else:
            cnr = np.nanmedian(eddy_cnr_vol[mask_img])
        cnr_dict[bvals_unique[i]] = cnr
        cnrs.append([bvals_unique[i], cnr])
    cnrs = np.array(cnrs)

    # Save to file

    cnr_file = os.path.join(stats_dir, 'eddy_median_cnr.txt')
    utils.save_txt(cnrs, cnr_file)

    # Format for consolidated dictionary (XNAT)

    stats_out_list = []
    for i in range(0, len(bvals_unique)):
        stats_out_list.append('b{}_median_{},{}'.format(bvals_unique[i], 'snr' if bvals_unique[i] == 0 else 'cnr', cnrs[i][1]))

    return cnr_dict, bvals, stats_out_list, cnr_warning_str

def scalar_info(dwi_file, bvals_file, fa_file, md_file, ad_file, rd_file, stats_dir, reg_type='FA'):

    print('EXTRACTING AVERAGE FA PER ROI AND LOCATION OF CORPUS CALLOSUM')

    temp_dir = utils.make_dir(stats_dir, 'TEMP')

    if reg_type == 'FA':
        subj2template_prefix = os.path.join(temp_dir, 'fa2template_')
        subj_file = fa_file
        template_file = SHARED_VARS.STANDARD_FA_FILE
    elif reg_type == 'b0':
        subj2template_prefix = os.path.join(temp_dir, 'b02template_')
        b0s_file, _, _ = utils.dwi_extract(dwi_file, bvals_file, temp_dir, target_bval=0, first_only=False)
        subj_file = utils.dwi_avg(b0s_file, temp_dir)
        template_file = SHARED_VARS.STANDARD_T2_FILE
    
    print('REGISTERING ATLAS TO PATIENT SPACE') # https://github.com/ANTsX/ANTs/wiki/Forward-and-inverse-warps-for-warping-images,-pointsets-and-Jacobians

    reg_cmd = 'antsRegistrationSyNQuick.sh -d 3 -f {} -m {} -n {} -o {}'.format(template_file, subj_file, SHARED_VARS.NUM_THREADS, subj2template_prefix)
    utils.run_cmd(reg_cmd)

    atlas2subj_file = os.path.join(stats_dir, 'atlas2subj.nii.gz')

    applyreg_cmd = 'antsApplyTransforms -d 3 -i {} -r {} -n NearestNeighbor -t [{},1] -t {} -o {}'.format(SHARED_VARS.ATLAS_FILE, 
                                                                                                      subj_file, 
                                                                                                      '{}0GenericAffine.mat'.format(subj2template_prefix), 
                                                                                                      '{}1InverseWarp.nii.gz'.format(subj2template_prefix), 
                                                                                                      atlas2subj_file)
    utils.run_cmd(applyreg_cmd)

    utils.move_file('{}0GenericAffine.mat'.format(subj2template_prefix), stats_dir)
    utils.move_file('{}1Warp.nii.gz'.format(subj2template_prefix), stats_dir)
    utils.move_file('{}1InverseWarp.nii.gz'.format(subj2template_prefix), stats_dir)

    print('PREPARING SCALAR VOLUMES AND ROIS FROM REGISTERED ATLAS')

    fa_img, _, _ = utils.load_nii(fa_file, ndim=3)
    md_img, _, _ = utils.load_nii(md_file, ndim=3)
    ad_img, _, _ = utils.load_nii(ad_file, ndim=3)
    rd_img, _, _ = utils.load_nii(rd_file, ndim=3)
    atlas2subj_img, _, _ = utils.load_nii(atlas2subj_file, ndim=3)

    roi_vals, roi_names = utils.load_atlas_labels(SHARED_VARS.ROI_NAMES_FILE)

    print('EXTRACTING ROI-WISE SCALAR VALUES')

    roi_med_fa = []
    roi_med_md = []
    roi_med_ad = []
    roi_med_rd = []
    for i in range(0, len(roi_names)):
        index = atlas2subj_img == roi_vals[i]
        roi_med_fa.append(np.nanmedian(fa_img[index]))
        roi_med_md.append(np.nanmedian(md_img[index]))
        roi_med_ad.append(np.nanmedian(ad_img[index]))
        roi_med_rd.append(np.nanmedian(rd_img[index]))

    roi_med_fa_list = []
    roi_med_md_list = []
    roi_med_ad_list = []
    roi_med_rd_list = []
    for i in range(0, len(roi_names)):
        roi_med_fa_list.append('{} {}'.format(roi_names[i], roi_med_fa[i]))
        roi_med_md_list.append('{} {}'.format(roi_names[i], roi_med_md[i]))
        roi_med_ad_list.append('{} {}'.format(roi_names[i], roi_med_ad[i]))
        roi_med_rd_list.append('{} {}'.format(roi_names[i], roi_med_rd[i]))

    roi_med_fa_file = os.path.join(stats_dir, 'roi_med_fa.txt')
    utils.write_str('\n'.join(roi_med_fa_list), roi_med_fa_file)

    roi_med_md_file = os.path.join(stats_dir, 'roi_med_md.txt')
    utils.write_str('\n'.join(roi_med_md_list), roi_med_md_file)

    roi_med_ad_file = os.path.join(stats_dir, 'roi_med_ad.txt')
    utils.write_str('\n'.join(roi_med_ad_list), roi_med_ad_file)

    roi_med_rd_file = os.path.join(stats_dir, 'roi_med_rd.txt')
    utils.write_str('\n'.join(roi_med_rd_list), roi_med_rd_file)

    # Format scalar info for consolidated stats

    stats_out_list = []
    for i in range(0, len(roi_names)):
        stats_out_list.append('{}_med_fa,{}'.format(roi_names[i], roi_med_fa[i]))
    for i in range(0, len(roi_names)):
        stats_out_list.append('{}_med_md,{}'.format(roi_names[i], roi_med_md[i]))
    for i in range(0, len(roi_names)):
        stats_out_list.append('{}_med_ad,{}'.format(roi_names[i], roi_med_ad[i]))
    for i in range(0, len(roi_names)):
        stats_out_list.append('{}_med_rd,{}'.format(roi_names[i], roi_med_rd[i]))

    print('CLEANING UP TEMP DIRECTORY')
    utils.remove_dir(temp_dir)

    # Localize the center of the glyph page (the corpus callosum in the human atlas, see center_labels in atlas.json)

    cc_center_voxel = utils.atlas_center_voxel(atlas2subj_img, SHARED_VARS.ATLAS_CENTER_LABELS)

    # Check for b-values that may be too high to allow for generalization of stats past QA

    scalar_info_warning_str = ''
    bvals = utils.load_txt(bvals_file, txt_type='bvals')
    if np.amax(bvals) > 1500 or np.amin(bvals[bvals > 0]) < 500:
        scalar_info_warning_str = 'b-values less than 500 or greater than 1500 s/mm2 detected. We recommend careful review of tensor fits prior to using them for purposes other than QA.'

    return roi_names, roi_med_fa, atlas2subj_file, cc_center_voxel, stats_out_list, scalar_info_warning_str

def orientation_check(mask_file, header_report, stats_dir, reg_type='FA'):

    # Checks that the image headers describe the anatomy (the pipeline trusts them, see utils.check_header_orientation),
    # with the atlas as the reference for what the anatomy should look like:
    # 1. Axis labels: whether the proportions of the subject's brain (extents along the world axes, size factored out)
    #    match the template's better after swapping world axes, as
    #    happens when an animal scanned prone/sphinx is stored as a supine human (anterior and superior swapped).
    # 2. Registration rotation: the rotation in the affine part of the subject-to-atlas registration. A large rotation
    #    means the header orientation is mislabelled or the registration failed.
    # Writes STATS/orientation_check.txt and returns stats.csv entries and PDF warnings.

    print('CHECKING HEADER ORIENTATION AGAINST THE {} ATLAS'.format(SHARED_VARS.ATLAS_NAME.upper()))

    report = ['Header orientation of the inputs (voxel axis i, j, k -> anatomical direction they point to, per the header):']
    report += ['- {}'.format(line) for line in header_report]
    warnings = []
    stats_out_list = []
    axis_names = ['R-L', 'A-P', 'S-I']

    # 1: brain proportions along the world axes

    mask_img, mask_aff, _ = utils.load_nii(mask_file, ndim=3)
    subj_ext = utils.mask_world_extent(mask_img, mask_aff)
    if os.path.exists(SHARED_VARS.ATLAS_MASK_FILE):
        tmpl_img, tmpl_aff, _ = utils.load_nii(SHARED_VARS.ATLAS_MASK_FILE, ndim=3)
    else:
        tmpl_img, tmpl_aff, _ = utils.load_nii(SHARED_VARS.STANDARD_FA_FILE, ndim=3)
        tmpl_img = np.nan_to_num(tmpl_img) > 0
    tmpl_ext = utils.mask_world_extent(tmpl_img, tmpl_aff)

    report.append('Brain extent (mm) along R-L, A-P, S-I: subject mask {}, atlas template {}'.format(
        ', '.join(['{:.1f}'.format(e) for e in subj_ext]), ', '.join(['{:.1f}'.format(e) for e in tmpl_ext])))

    if np.all(np.isfinite(subj_ext)) and np.all(np.isfinite(tmpl_ext)) and np.all(subj_ext > 0) and np.all(tmpl_ext > 0):

        scale = float(np.exp(np.mean(np.log(subj_ext / tmpl_ext)))) # overall size difference, factored out so only proportions are compared

        def _axis_err(perm):
            return float(np.sum(np.abs(np.log(subj_ext[list(perm)] / (scale * tmpl_ext)))))
        errs = {perm: _axis_err(perm) for perm in itertools.permutations(range(3))}
        best_perm = min(errs, key=errs.get)
        if np.amax(tmpl_ext) / np.amin(tmpl_ext) < 1.15:
            report.append('Axis label check skipped: the template brain is about equally long along every axis.')
        else:
            report.append('Axis label check: mismatch of brain proportions {:.2f} as labelled, {:.2f} for the best axis swap'.format(errs[(0, 1, 2)], errs[best_perm]))
            if best_perm != (0, 1, 2) and errs[(0, 1, 2)] > 0.2 and errs[best_perm] < 0.5 * errs[(0, 1, 2)]:
                swapped = ['the subject {} axis looks like the atlas {} axis'.format(axis_names[best_perm[k]], axis_names[k]) for k in range(3) if best_perm[k] != k]
                warnings.append('The brain proportions along the header axes do not match the {} ({}). This often means the header orientation is mislabelled, for example an animal scanned prone or in sphinx position stored as a supine human, but a field of view that cuts off part of the brain can cause it too. Check the orientation labels of the images in a viewer and the FA ROI alignment page.'.format(SHARED_VARS.ATLAS_DESCRIPTION, '; '.join(swapped)))

    # 2: rotation in the affine part of the atlas registration (ANTs/ITK affine, template -> subject)

    affine_file = os.path.join(stats_dir, '{}2template_0GenericAffine.mat'.format('fa' if reg_type == 'FA' else 'b0'))
    if os.path.exists(affine_file):
        mat = loadmat(affine_file)
        key = [k for k in mat.keys() if k.startswith('AffineTransform')][0]
        A = np.array(mat[key]).ravel()[:9].reshape(3, 3)
        U, S, Vt = np.linalg.svd(A)
        R = U.dot(Vt)
        angle = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        report.append('Atlas registration: affine rotation {:.1f} deg, scale factors {}'.format(angle, ', '.join(['{:.2f}'.format(v) for v in S])))
        stats_out_list.append('atlas_registration_rotation_deg,{}'.format(angle))
        if angle > 30:
            warnings.append('The affine registration to the {} rotated the subject by {:.0f} degrees. Either the header orientation is mislabelled (for example prone/sphinx position stored as supine) or the registration failed. Check the FA ROI alignment page before using any ROI value.'.format(SHARED_VARS.ATLAS_DESCRIPTION, angle))
    else:
        report.append('Atlas registration affine not found ({}), rotation check skipped.'.format(affine_file))

    utils.write_str('\n'.join(report + ['Warnings:'] + ['- {}'.format(w) for w in warnings]), os.path.join(stats_dir, 'orientation_check.txt'))

    return stats_out_list, warnings

def stats_out(motion_stats_out_list, cnr_stats_out_list, fa_stats_out_list, stats_dir):
    
    print('WRITING STATS TO CSV...')
    
    stats_out_list = []
    stats_out_list.append('\n'.join(motion_stats_out_list))
    stats_out_list.append('\n'.join(cnr_stats_out_list))
    stats_out_list.append('\n'.join(fa_stats_out_list))
    stats_out_str = '\n'.join(stats_out_list)

    utils.write_str(stats_out_str, os.path.join(stats_dir, 'stats.csv'))

def gradcheck(dwi_file, bvals_file, bvecs_file, mask_file, corr_dir):

    dwi_prefix = utils.get_prefix(dwi_file)

    print('CHECKING GRADIENTS FOR {}'.format(dwi_prefix))

    temp_dir = utils.make_dir(corr_dir, 'TEMP')

    corrected_bvals_file = os.path.join(corr_dir, '{}.bval'.format(dwi_prefix))
    corrected_bvecs_file = os.path.join(corr_dir, '{}.bvec'.format(dwi_prefix))

    if os.path.exists(corrected_bvals_file): # dwigradcheck bug: does not force overwrite of output files with -force flag
        print('CORRECTED BVALS FILE ALREADY EXISTS, COMPENSATING FOR DWIGRADCHECK BUG (FAILS TO OVERWRITE)')
        utils.remove_file(corrected_bvals_file)
    if os.path.exists(corrected_bvecs_file):
        print('CORRECTED BVECS FILE ALREADY EXISTS, COMPENSATING FOR DWIGRADCHECK BUG (FAILS TO OVERWRITE)')
        utils.remove_file(corrected_bvecs_file)

    gradcheck_cmd = 'dwigradcheck {} -fslgrad {} {} -export_grad_fsl {} {} -mask {} -scratch {} -force -nthreads {}'.format(dwi_file, bvecs_file, bvals_file, corrected_bvecs_file, corrected_bvals_file, mask_file, temp_dir, SHARED_VARS.NUM_THREADS-1)
    utils.run_cmd(gradcheck_cmd)

    print('CLEANING UP TEMP DIRECTORY')
    utils.remove_dir(temp_dir)

    return corrected_bvals_file, corrected_bvecs_file

# Helper Functions

def _erode_mask(mask_img):

    for i in range(mask_img.shape[2]):
        mask_img[:, :, i] = ndimage.binary_erosion(mask_img[:, :, i], structure=np.ones((3, 3)))
    return mask_img