classdef MOVRPTW < PROBLEM
% <2026> <multi> <real> <constrained> <real-world>
% MOVRPTW - Multi-objective vehicle routing problem with time windows.
%   Solomon VRPTW benchmark instances (capacity + time-window constraints).
%   Both objectives are minimized:
%       f1 = number of vehicles used
%       f2 = total travel distance (Euclidean, truncated to one decimal; travel time =
%            distance)
%   Constraint (single column, normalized):
%       g1 = sum_r max(0, load_r - Q)/Q + sum_r latege_r/horizon
%       (capacity violation fraction + time-window lateness fraction)
%
%   Encoding (real random-key with delimiters, same as MOVRP):
%       D = n + (Kmax-1) genes in [0,1].  Sorting the genome gives a global
%       order; customer genes (1..n) give the visiting sequence and the
%       Kmax-1 delimiter genes cut it into routes.  NO REPAIR: capacity and
%       time-window violations stay explicit constraints (genuine CMOP).
%
%   Initialization: 30% of the population are randomized nearest-neighbour
%   giant tours split by a capacity+TW-aware greedy first-fit, the rest are
%       uniform random keys (construction heuristic, standard VRPTW practice).
%
%   par1 = instance name in instances/ (default C101)
%   par2 = Kmax override (0 = auto: 25)

    properties(SetAccess = private)
        n        % number of customers
        Q        % vehicle capacity
        demand   % 1 x (n+1), node 1 = depot
        ready    % 1 x (n+1) earliest service start
        due      % 1 x (n+1) latest service start
        service  % 1 x (n+1) service durations
        DM       % (n+1) x (n+1) Euclidean distance matrix, node 1 = depot
        Kmax     % maximum number of routes expressible by a genome
        horizon  % depot time-window width (TW normalization denominator)
        lastDec  % cache of the last decoded decision matrix
        lastVeh; lastDist; lastCV
    end
    methods
        %% Default settings of the problem
        function Setting(obj)
            [inst,Kover] = obj.ParameterSet('C101',0);
            file = fullfile(fileparts(mfilename('fullpath')),'instances',[inst '.txt']);
            if exist(file,'file') ~= 2
                error('MOVRPTW: instance data file not found: %s',file);
            end
            lines = regexp(fileread(file),'\r?\n','split');
            Q = NaN; rows = zeros(0,7);
            for i = 1:numel(lines)
                v = sscanf(lines{i},'%f');
                if isnan(Q) && numel(v) == 2
                    Q = v(2);
                elseif numel(v) == 7
                    rows(end+1,:) = v; %#ok<AGROW>
                end
            end
            XY  = rows(:,2:3);
            obj.n       = size(rows,1) - 1;
            obj.Q       = Q;
            obj.demand  = rows(:,4).';
            obj.ready   = rows(:,5).';
            obj.due     = rows(:,6).';
            obj.service = rows(:,7).';
            % Experiment: distances truncated to 1 decimal
            % (full precision makes borderline depot returns infeasible on
            %  tight-horizon classes like R101, and breaks BKS comparability)
            obj.DM      = floor(sqrt((XY(:,1) - XY(:,1)').^2 + (XY(:,2) - XY(:,2)').^2)*10)/10;
            if Kover > 0
                obj.Kmax = min(obj.n,Kover);
            else
                obj.Kmax = min(obj.n,30);   % headroom above BKS counts; tight-horizon R1 needs >25 during construction
            end
            obj.horizon = max(obj.due(1) - obj.ready(1),1);
            if isempty(obj.M); obj.M = 2; end
            obj.D        = obj.n + obj.Kmax - 1;
            obj.encoding = 1 + zeros(1,obj.D);
            obj.lower    = zeros(1,obj.D);
            obj.upper    = ones(1,obj.D);
            obj.lastDec  = [];
        end
        %% Random-key initialization (40% randomized nearest-neighbour + random)
        function Population = Initialization(obj,N,NDC)
            if nargin < 2, N = obj.N; end
            if nargin < 3, NDC = []; end
            PopDec = rand(N,obj.D);
            nN = min(N,ceil(0.4*N));
            for i = 1:nN
                if i <= ceil(nN/2)
                    [tour,cuts] = i1_construct(obj);   % time-oriented, feasible on R/RC classes
                else
                    tour = nn_tour(obj);
                    cuts = greedy_cuts(obj,tour);
                end
                PopDec(i,:) = obj.Encode(tour,cuts);
            end
            if ~isempty(NDC)
                NDC(:,obj.encoding==1) = min(max(NDC(:,obj.encoding==1),0),1);
                Population = obj.Evaluation(PopDec,NDC);
            else
                Population = obj.Evaluation(PopDec);
            end
        end
        %% Calculate objective values
        function PopObj = CalObj(obj,PopDec)
            if ~isequal(obj.lastDec,PopDec)
                [obj.lastVeh,obj.lastDist,obj.lastCV] = obj.Decode(PopDec);
                obj.lastDec = PopDec;
            end
            PopObj = [obj.lastVeh,obj.lastDist];
        end
        %% Calculate constraint violations
        function PopCon = CalCon(obj,PopDec)
            if ~isequal(obj.lastDec,PopDec)
                [obj.lastVeh,obj.lastDist,obj.lastCV] = obj.Decode(PopDec);
                obj.lastDec = PopDec;
            end
            PopCon = obj.lastCV;
        end
        %% Reference point for hypervolume (true Pareto front unknown)
        function R = GetOptimum(obj,~)
            R = [obj.Kmax+1, ceil((obj.n+1)*max(obj.DM(:)))];
        end
        %% Canonical genome for a (giant tour, cut counts) solution
        function x = Encode(obj,tour,cuts)
            n = numel(tour);
            cuts = sort(cuts(:).');
            if numel(cuts) > obj.Kmax-1, cuts = cuts(end-obj.Kmax+2:end); end
            x = zeros(1,obj.D);
            x(tour) = 0.1 + (1:n)*(0.8/n);
            cuts = sort(cuts(:).');
            for j = 1:numel(cuts)
                c = cuts(j);
                if c == 0
                    key = 0.05;
                elseif c == n
                    key = 0.95;
                else
                    key = 0.1 + (c+0.5)*(0.8/n);
                end
                x(n+j) = min(0.999,max(0.001,key + j*1e-9));
            end
        end
    end
    methods(Access = private)
        function [Veh,Dist,CV] = Decode(obj,PopDec)
            N   = size(PopDec,1);
            n   = obj.n;
            m   = n + 1;
            DMv = obj.DM(:);
            dem = obj.demand; rdy = obj.ready; du = obj.due; svc = obj.service;
            [~,ord] = sort(PopDec,2);
            isc = ord <= n;
            ccc = cumsum(isc,2);
            Veh  = zeros(N,1); Dist = zeros(N,1); CV = zeros(N,1);
            for i = 1:N
                cust = ord(i,isc(i,:));
                cuts = ccc(i,~isc(i,:));
                e = unique([0,cuts,n]);
                for g = 1:numel(e)-1
                    seg = cust(e(g)+1:e(g+1));
                    if isempty(seg), continue; end
                    Veh(i)  = Veh(i) + 1;
                    load    = sum(dem(seg+1));
                    if load > obj.Q
                        CV(i) = CV(i) + (load - obj.Q)/obj.Q;
                    end
                    p = [1,seg+1,1];
                    Dist(i) = Dist(i) + sum(DMv(p(1:end-1) + (p(2:end)-1)*m));
                    % forward time pass: waiting + lateness accumulation
                    t = rdy(1);
                    prev = 1;
                    for k = seg
                        t = max(t + DMv(prev + k*m), rdy(k+1));
                        if t > du(k+1)
                            CV(i) = CV(i) + (t - du(k+1))/obj.horizon;
                        end
                        t = t + svc(k+1);
                        prev = k + 1;
                    end
                    tback = t + DMv(prev);
                    if tback > du(1)
                        CV(i) = CV(i) + (tback - du(1))/obj.horizon;
                    end
                end
            end
        end
    end
end

function tour = nn_tour(obj)
% randomized nearest-neighbour giant tour over all customers
    n = obj.n;
    unvisited = true(1,n);
    tour = zeros(1,n);
    cur = 1;   % depot
    for k = 1:n
        cand = find(unvisited);
        d = obj.DM(cur,cand+1);
        % pick randomly among the 3 nearest unvisited customers
        [~,srt] = sort(d);
        take = srt(min(3,numel(srt)));
        nxt = cand(take(randi(numel(take))));
        tour(k) = nxt; unvisited(nxt) = false; cur = nxt + 1;
    end
end

function [tour,cuts] = i1_construct(obj)
% Solomon I1 insertion construction (time-oriented): feasible on tight-TW
% random-geometry classes (R1/RC1) where nearest-neighbour tours are not.
% Routes are built directly; the giant tour is their concatenation.
% Randomization: candidate lists are occasionally shuffled.
    n = obj.n;
    unrouted = true(1,n);
    routes = {};
    while any(unrouted)
        % seed: unrouted customer with the earliest due date (with jitter)
        cand = find(unrouted);
        [~,srt] = sort(obj.due(cand+1) + rand(1,numel(cand))*0.05*max(obj.due(cand+1)));
        seed = cand(srt(1));
        route = seed;
        unrouted(seed) = false;
        while true
            bestc = 0; bestpos = 0; bestcost = inf;
            for c = cand(unrouted(cand))
                for pos = 1:numel(route)+1
                    newr = [route(1:pos-1), c, route(pos:end)];
                    if ~route_feasible(obj,newr), continue; end
                    % I1 criterion: distance detour + schedule (push-forward) delay
                    if pos == 1, i = 1; else, i = route(pos-1)+1; end
                    if pos > numel(route), j = 1; else, j = route(pos)+1; end
                    detour = obj.DM(i,c+1) + obj.DM(c+1,j) - obj.DM(i,j);
                    delay = route_endtime(obj,newr) - route_endtime(obj,route);
                    cost = 1.0*detour + 1.0*delay;
                    if cost < bestcost - 1e-9
                        bestcost = cost; bestc = c; bestpos = pos;
                    end
                end
            end
            if bestc == 0, break; end
            route = [route(1:bestpos-1), bestc, route(bestpos:end)];
            unrouted(bestc) = false;
            cand = find(unrouted);
            if isempty(cand), break; end
        end
        routes{end+1} = route; %#ok<AGROW>
    end
    L = cellfun(@numel,routes);
    tour = cell2mat(routes);
    cuts = cumsum(L(1:end-1));
    % encodeable check
    if numel(routes) > obj.Kmax
        e = [0,cuts,n];
        while numel(e)-2 > obj.Kmax-1
            len = diff(e);
            [~,mi] = min(len(1:end-1) + len(2:end));
            e(mi+1) = [];
        end
        cuts = e(2:end-1);
    end
end

function ok = route_feasible(obj,seg)
    [~,load,late] = route_eval(obj,seg);
    ok = load <= obj.Q + 1e-9 && late <= 1e-9;
end

function [dist,load,late] = route_eval(obj,seg)
    if isempty(seg), dist = 0; load = 0; late = 0; return; end
    m = obj.n + 1;
    DMv = obj.DM(:);
    p = [1,seg+1,1];
    dist = sum(DMv(p(1:end-1) + (p(2:end)-1)*m));
    load = sum(obj.demand(seg+1));
    t = obj.ready(1); prev = 1;
    late = 0;
    for k = seg
        t = max(t + DMv(prev + k*m), obj.ready(k+1));
        if t > obj.due(k+1), late = late + (t - obj.due(k+1)); end
        t = t + obj.service(k+1);
        prev = k + 1;
    end
    t = t + DMv(prev);   % (prev,depot): linear index is just prev
    if t > obj.due(1), late = late + (t - obj.due(1)); end
end

function cuts = greedy_cuts(obj,tour)
% capacity + time-window aware greedy split of a giant tour: open a new route
% whenever appending the next customer would exceed capacity OR arrive after
% its due date (so NN seeds are essentially TW-feasible from the start)
    cuts = [];
    load = 0; t = obj.ready(1); prev = 1;
    for k = 1:numel(tour)
        c = tour(k) + 1;
        tk = max(t + obj.DM(prev,c), obj.ready(c));
        if load > 0 && (load + obj.demand(c) > obj.Q || tk > obj.due(c))
            cuts(end+1) = k-1; %#ok<AGROW>
            load = obj.demand(c);
            t = max(obj.ready(1) + obj.DM(1,c), obj.ready(c)) + obj.service(c);
        else
            load = load + obj.demand(c);
            t = tk + obj.service(c);
        end
        prev = c;
    end
    % tight time windows can produce more routes than the genome can encode:
    % repeatedly merge the adjacent route pair with the smallest total demand
    e = [0,cuts,numel(tour)];
    while numel(e)-2 > obj.Kmax-1
        len = diff(e);
        [~,mi] = min(len(1:end-1) + len(2:end));
        e(mi+1) = [];
    end
    cuts = e(2:end-1);
end

function t = route_endtime(obj,seg)
% forward TW pass returning the route completion time (depot return)
    m = obj.n + 1;
    DMv = obj.DM(:);
    t = obj.ready(1); prev = 1;
    for k = seg
        t = max(t + DMv(prev + k*m), obj.ready(k+1));
        t = t + obj.service(k+1);
        prev = k + 1;
    end
    t = t + DMv(prev);   % (prev,depot): linear index is just prev
end

