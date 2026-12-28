function oneway_s5b_pharlap(input_mat, output_dir)
% One matched full-medium PHaRLAP O-mode bubble trajectory.
ph = 'D:/pharlap/pharlap_4.7.4';
addpath(fullfile(ph, 'mex'), '-begin');
addpath(genpath(fullfile(ph, 'src', 'matlab')), '-end');
setenv('NRT_NUM_THREADS', '1');
assert(endsWith(lower(which('raytrace_3d_sp')), '.mexw64'), 'S5B:Mex', 'PH MEX unavailable');
in = load(input_mat);
assert(numel(in.initial_position_km)==3 && numel(in.initial_p)==3);
assert(all(isfinite(in.ne_cm3(:))) && all(in.ne_cm3(:)>=0));
assert(all(in.collision_Hz(:)==0));
position = 1000 * in.initial_position_km(:)';
p = in.initial_p(:)';
initial = struct('pos_x',position(1),'pos_y',position(2),'pos_z',position(3), ...
    'dir_x',p(1),'dir_y',p(2),'dir_z',p(3), ...
    'group_path',0,'geom_path',0,'phase_path',0,'absorption',0, ...
    'indep_var',0,'ODE_step_size',in.tol(2)*1000);
clear raytrace_3d_sp;
tic;
[ray_data, ray_path_data, ray_state_vec] = raytrace_3d_sp( ...
    0,0,0,70,0,8,1,1,in.tol,6371000,in.ne_cm3,in.ne_cm3,in.collision_Hz, ...
    in.iono_grid_parms,in.Bx_T,in.By_T,in.Bz_T,in.geomag_grid_parms,initial);
elapsed_s = toc;
case_id = 'bubble';
runtime = struct('matlab_version',version,'mex_path',which('raytrace_3d_sp'), ...
    'threads',getenv('NRT_NUM_THREADS'),'elapsed_s',elapsed_s);
save(fullfile(output_dir, 'ph_bubble_native.mat'), ...
    'ray_data','ray_path_data','ray_state_vec','initial','case_id','runtime','-v7');
fprintf('S5B_PH_COMPLETE label=%g points=%d elapsed=%.3f s\n', ...
    ray_data.ray_label(end), numel(ray_state_vec.pos_x), elapsed_s);
clear raytrace_3d_sp;
end
