function [source, detail] = illumination(source, phys, options)
%ILLUMINATION Bind immutable Gaussian/current/SWE data to BOR quadrature points.
% No simulation rows, GUI state, path changes, or external solver dependencies.
detail=struct();
if ~isfield(source,'illumination'),return;end
beam=source.illumination;
assert(isstruct(beam)&&all(isfield(beam,{'kind','source'})), ...
    'BOR illumination requires kind and source.');
beam.options=defaults(beam,options);
switch lower(beam.kind)
    case {'gauss','gaussian'},beam.kind='gaussian';evaluator=@drd_bor_closed_gaussian.gaussian_source;
    case {'j','currents'},beam.kind='currents';evaluator=@drd_bor_closed_green.green_surface_transfer;
    case {'q','swe'},beam.kind='swe';evaluator=@drd_bor_closed_swe.swe_field;
    otherwise,error('BOR:Illumination','Illumination must be Gaussian, currents J, or SWE Q.');
end
assert(isscalar(beam.source),'BOR accepts exactly one complete main source.');
beam.options.calculate_electric=true;beam.options.calculate_magnetic=false;
beam.options.calculate_current=false;beam.options.operation='near';
if ~isfield(beam.options,'evaluation'),beam.options.evaluation='near';end
if strcmp(beam.kind,'currents')&&~isfield(beam.options,'algorithm'),beam.options.algorithm='direct';end
if strcmp(beam.kind,'swe'),assert(isfield(beam.source,'Q')||isfield(beam.source,'Q_precision'),'SWE illumination requires a complete Q model.');end
frame=struct('translation_to_global_m',[0 0 0],'rotation_to_global',eye(3));
if isfield(source,'frame'),frame=source.frame;end
R=frame.rotation_to_global;t=reshape(frame.translation_to_global_m,1,3);
assert(isequal(size(R),[3 3])&&norm(R.'*R-eye(3),'fro')<1e-10&&det(R)>0,'Invalid BOR coordinate frame.');
edge=[];
if isfield(source,'ptd')&&isfield(source.ptd,'enabled')&&source.ptd.enabled
    edge=source.ptd;
    assert(isfield(edge,'source')&&isstruct(edge.source),'PTD enabled: boundary E/H source is missing.');
    for key={'xyz_m','normal_xyz','edge_tangent_xyz','inward_tangent_xyz','dl_m','group_id', ...
            'incident_E_Vpm','incident_H_Apm','direction_to_source_xyz'}
        assert(isfield(edge.source,key{1})||isfield(edge.source,[key{1} '_precision_components']), ...
            ['PTD enabled: missing ' key{1} '.']);
    end
    edge.options=defaults(edge,options);edge.options.mode='near';
    edge.options.calculate_electric=true;edge.options.calculate_magnetic=false;
    check_frequency(edge,phys);
end
check_frequency(beam,phys);
negative=isfield(options,'time_convention')&&strcmp(options.time_convention,'exp(-iwt)');
source.incident=struct('type','callback','evaluate_e',@evaluate);
source=rmfield(source,'illumination');
if isfield(source,'ptd'),source=rmfield(source,'ptd');end
detail=struct('kind',beam.kind,'options',beam.options,'ptd_enabled',~isempty(edge), ...
    'assembly_precision','fp64_compat','frame',frame, ...
    'policy','Evaluate fixed source data at BOR points; convert fields to FP64 assembly.');
if ~isempty(edge),detail.ptd_options=edge.options;end

    function E=evaluate(x)
        target=struct('xyz_m',x*R.'+t);
        [field,~]=evaluator(beam.source,target,phys,beam.options);
        E=field_double(field,beam.options);
        if ~isempty(edge)
            [diffracted,~]=drd_bor_closed_ptd.ptd_shore_yaghjian(edge.source,target,phys,edge.options);
            E=E+field_double(diffracted,edge.options);
        end
        E=E*R;
        if negative,E=conj(E);end
        assert(isequal(size(E),size(x))&&all(isfinite(E(:))),'Invalid BOR incident E field.');
    end
end

function E=field_double(f,o)
E=f.E_Vpm;
for suffix={'_precision_components','_mantissa_exponent'}
    key=['E_Vpm' suffix{1}];if isfield(f,key)&&~isempty(f.(key)),E=f.(key);break;end
end
E=drd_bor_closed.core.precision_io('value',E,'fp64_compat',o);
end
function o=defaults(beam,bor)
o=struct('precision','fp64_compat','backend','mcode_serial','precision_bits',256);
if isfield(beam,'options'),for key=fieldnames(beam.options).',o.(key{1})=beam.options.(key{1});end,end
o.precision=drd_bor_closed.core.precision_io('mode',o.precision);
if ~strcmp(o.precision,'fp64_compat'),o.return_precision_components=true;end
assert(~isfield(o,'backend_function')||isempty(o.backend_function),'Use an installed illumination backend.');
end
function check_frequency(beam,phys)
if isfield(beam,'phys')&&isfield(beam.phys,'k')
    assert(isequal(beam.phys.k,phys.k),'BOR and illumination must use the same frequency/medium.');
end
end
