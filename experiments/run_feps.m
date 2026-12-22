function results = run_feps(study,platRoot,out,repeats,budget,subset)
% RUN_FEPS  Serial PlatEMO experiments. Run from this directory.
% run_feps('main',platRoot,'results/main')
% Modes: main, ablation, sensitivity, complexity, vrptw.
% Optional trailing inputs: repetitions, maxFE and problem indices.
% Use separate output directories for separate experiments. Start with a
% clean path and PlatEMO 4.17. Seeds are for new runs, not historical replay.
% For timing use -singleCompThread. Trace columns are FE before/after,
% target EP, actual EP, DP, FR, DE flag, EP/DP/mixed offspring counts,
% MP calls/deletions, DP rebuilds, EP calls/deletions, iteration seconds,
% feedback/MP/DP/EP/offspring seconds, and total offspring count.
study = validatestring(study,{'main','ablation','sensitivity','complexity','vrptw'});
routing = strcmp(study,'vrptw');
timing = strcmp(study,'complexity');
if nargin<4 || isempty(repeats), repeats=30-20*(routing||timing); end
if nargin<5 || isempty(budget), budget=100000; end
if isfolder(out) && ~isempty(dir(fullfile(out,'*.mat')))
    error('Please select a fresh output directory.');
end
if ~isfolder(out), mkdir(out); end
root=fileparts(mfilename('fullpath'));
old=path; state=rng;
restorePath=onCleanup(@()path(old));
restoreRng=onCleanup(@()rng(state));
assert(isfile(fullfile(platRoot,'Algorithms','ALGORITHM.m')),'Expected the PlatEMO directory.');
addpath(genpath(platRoot));
code='FEPS';
if routing, code='VRPTW'; end
addpath(fullfile(root,'..','algorithms',code));
addpath(fullfile(root,'instrumented'));
probs=["LIRCMOP"+(1:14),"MW"+(1:14),"ZXH_CF"+(1:16), ...
    "DC1_DTLZ1","DC1_DTLZ3","DC2_DTLZ1","DC2_DTLZ3","DC3_DTLZ1","DC3_DTLZ3"];
M=[2*ones(1,12),3,3,2*ones(1,14),3*ones(1,12),2*ones(1,4),3*ones(1,6)];
M(14+[4 8 14])=3;
D=[30*ones(1,14),15*ones(1,14),13*ones(1,12),12*ones(1,4),repmat([7 12],1,3)];
sizes=100; params={[]}; base=20260923;
switch study
    case 'main'
        names={'CMOEA','APSEA','BiCo','C3M','CCMO','CMOEMT','CTAEA','DSPCMDE','MOEADDAE','PPS'};
    case 'ablation'
        names={'CMOEA','CMOEA_FIX','CMOEA_NOG','CMOEA_FRONLY','FEPS_LIN'};
    case 'sensitivity'
        base=20260924;
        [aa,bb]=ndgrid([.1 .3 .5 .7],[.02 .05 .10]);
        params=num2cell([aa(:) bb(:)],2);
        names={'CMOEA_SENS'};
    case 'complexity'
        base=20260924; names={'FEPSCost'}; sizes=[50 100 150 200];
        idx=[10 25 32 46]; probs=probs(idx); M=M(idx); D=D(idx);
    case 'vrptw'
        probs=["C101","C201","R101","R201","RC101","RC201"];
        names={'CCMO_VRP','APSEA_VRP','BiCo_VRP','FEPSVRP_T'};
end
if nargin<6 || isempty(subset), subset=1:numel(probs); end
assert(isvector(subset) && numel(unique(subset))==numel(subset));
rows=cell(0,9); fronts={}; feasible={};
for i=reshape(subset,1,[])
    prob=char(probs(i)); first=size(rows,1)+1;
    for r=1:repeats
        for j=1:numel(names)
            for k=1:numel(params)
                for N=sizes
                    alg=names{j}; label=alg; seed=base+7919*r;
                    if routing, seed=7919*r+101*j+mod(sum(double(prob)),997); end
                    rng(seed,'twister');
                    if routing
                        P=MOVRPTW('N',N,'maxFE',budget,'parameter',{prob,0});
                    else
                        P=feval(prob,'M',M(i),'D',D(i),'N',N,'maxFE',budget,'parameter',{});
                    end
                    if ~isempty(params{k}), label=sprintf('a%02d_b%02d',round(100*params{k})); end
                    A=feval(alg,'parameter',num2cell(params{k}),'save',1,'outputFcn',@(~,~)[]);
                    timer=tic; A.Solve(P); elapsed=toc(timer);
                    pop=A.result{end,2}; O=pop.objs; C=pop.cons;
                    assert(P.FE>=budget);
                    ig=NaN; hv=NaN; trace=[];
                    if timing
                        trace=A.metric.trace;
                        assert(sum(trace(:,22))+N==P.FE);
                    elseif strcmp(study,'sensitivity')
                        trace=A.metric.traj;
                    end
                    if routing
                        if isempty(pop.best)
                            fronts{end+1}=zeros(0,P.M);
                        else
                            fronts{end+1}=pop.best.objs;
                        end
                        feasible{end+1}=O(all(C<=0,2),:);
                    elseif ~isempty(pop.best)
                        ig=IGDp(pop,P.optimum); hv=HV(pop,P.optimum);
                    end
                    rows(end+1,:)={label,prob,r,seed,N,P.FE,elapsed,ig,hv};
                    file=fullfile(out,sprintf('%s_%s_N%d_r%02d.mat',label,prob,N,r));
                    save(file,'O','C','trace','seed','elapsed','budget');
                end
            end
        end
    end
    if routing
        ix=first:size(rows,1);
        [ig,hv]=routing_metrics(fronts(ix),feasible(ix));
        rows(ix,8:9)=num2cell([ig hv]);
    end
    results=cell2table(rows,'VariableNames',{'alg','prob','run','seed','N','FE','runtime','IGDp','HV'});
    writetable(results,fullfile(out,[study '.csv']));
    fprintf('%s: %d runs written\n',prob,height(results));
end
end

function [ig,hv]=routing_metrics(fronts,feasible)
% Shared bounds across all feasible final points; pool only nondominated fronts.
F=vertcat(fronts{:}); G=vertcat(feasible{:});
ig=nan(numel(fronts),1); hv=ig;
if isempty(F), return; end
R=F(NDSort(F,1)==1,:);
lo=min(G,[],1); hi=max(G,[],1); span=hi-lo; span(span<1e-12)=1;
for j=1:numel(fronts)
    O=fronts{j};
    if isempty(O), continue; end
    z=zeros(size(O,1),1);
    hv(j)=HV(SOLUTION(z,O,z),hi);
    ig(j)=IGDp(SOLUTION(z,(O-lo)./span,z),(R-lo)./span);
end
end
