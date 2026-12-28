function oneway_s4w_pharlap(input_mat, output_dir)
% Batch PHaRLAP 3-D spherical O-mode runs on the three supplied media.
ph = 'D:/pharlap/pharlap_4.7.4';
addpath(fullfile(ph, 'mex'), '-begin');
addpath(genpath(fullfile(ph, 'src', 'matlab')), '-end');
setenv('NRT_NUM_THREADS', '1');
assert(endsWith(lower(which('raytrace_3d_sp')), '.mexw64'), 'S4W:Mex', 'PH 3-D spherical MEX unavailable');
assert(license('test', 'MATLAB'), 'S4W:License', 'MATLAB license unavailable');
in = load(input_mat);
names = {'smooth','tid01','tid05'};
assert(isequal(size(in.initial_position_km), [3,3]));
assert(isequal(size(in.initial_p), [3,3]));
assert(size(in.ne_cm3,4)==3 && all(isfinite(in.ne_cm3(:))) && all(in.ne_cm3(:)>=0));
assert(all(in.collision_Hz(:)==0));
for j = 1:3
    position = 1000 * in.initial_position_km(j,:);
    p = in.initial_p(j,:);
    initial = struct('pos_x',position(1),'pos_y',position(2),'pos_z',position(3), ...
        'dir_x',p(1),'dir_y',p(2),'dir_z',p(3), ...
        'group_path',0,'geom_path',0,'phase_path',0,'absorption',0, ...
        'indep_var',0,'ODE_step_size',in.tol(2)*1000);
    clear raytrace_3d_sp;
    ne = in.ne_cm3(:,:,:,j);
    tic;
    [ray_data, ray_path_data, ray_state_vec] = raytrace_3d_sp( ...
        0,0,0,70,0,8,1,1,in.tol,6371000,ne,ne,in.collision_Hz, ...
        in.iono_grid_parms,in.Bx_T,in.By_T,in.Bz_T,in.geomag_grid_parms,initial);
    elapsed_s = toc;
    case_id = names{j};
    runtime = struct('matlab_version',version,'mex_path',which('raytrace_3d_sp'), ...
        'threads',getenv('NRT_NUM_THREADS'),'elapsed_s',elapsed_s);
    save(fullfile(output_dir, ['ph_' case_id '_native.mat']), ...
        'ray_data','ray_path_data','ray_state_vec','initial','case_id','runtime','-v7');
    fprintf('S4W_PH_COMPLETE %s label=%g points=%d elapsed=%.3f s\n', ...
        case_id, ray_data.ray_label(end), numel(ray_state_vec.pos_x), elapsed_s);
end
clear raytrace_3d_sp;
end
