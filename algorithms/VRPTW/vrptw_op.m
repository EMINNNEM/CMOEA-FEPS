function Off = vrptw_op(Problem,PA,PB)
%VRPTW_OP - Shared VRPTW variation + local search operator for fair CMOEA comparison.
%   Identical to the local vrptw_op in GenOff.m:
%     - Order Crossover (OX, p=0.9) + cut-count inheritance (p=0.5)
%     - Swap / Relocate / Cut-jitter mutation (each p=0.3)
%     - Lexicographic (CV first, then distance) local search:
%         ls_2opt, ls_relocate (p=0.6), ls_eliminate (p=0.3), ls_repair (p=0.3), ls_2opt
%     - Re-encode via Problem.Encode and evaluate once per offspring (1 FE).
    if isempty(PA) || isempty(PB), Off = []; return; end
    A = PA.decs; B = PB.decs;
    N = min(size(A,1), size(B,1));
    n = Problem.n;
    X = zeros(N,Problem.D);
    for i = 1:N
        [tourA,cutsA] = dec_tour(A(i,:),n);
        [tourB,cutsB] = dec_tour(B(i,:),n);
        if rand < 0.9, child = ox(tourA,tourB); else, child = tourA; end
        if rand < 0.5, cuts = cutsA; else, cuts = cutsB; end
        if rand < 0.3, child = mut_swap(child); end
        if rand < 0.3, child = mut_relocate(child); end
        if rand < 0.3, cuts = mut_cuts(cuts,n); end
        routes = split_routes(child,cuts);
        routes = ls_2opt(Problem,routes);
        if rand < 0.6, routes = ls_relocate(Problem,routes,10,4); end
        if rand < 0.3
            routes = ls_eliminate(Problem,routes);
            routes = ls_2opt(Problem,routes);
        end
        if rand < 0.3
            routes = ls_repair(Problem,routes,8);
        end
        routes = ls_2opt(Problem,routes);
        [tour2,cuts2] = flatten_routes(routes);
        X(i,:) = Problem.Encode(tour2,cuts2);
    end
    Off = Problem.Evaluation(X);
end

function [tour,cuts] = dec_tour(x,n)
    [~,ord] = sort(x);
    isc = ord <= n;
    ccc = cumsum(isc);
    tour = ord(isc);
    cuts = unique(ccc(~isc));
    cuts = cuts(cuts > 0 & cuts < n);
end

function routes = split_routes(tour,cuts)
    e = unique([0,cuts,numel(tour)]);
    routes = cell(1,numel(e)-1);
    for g = 1:numel(e)-1
        routes{g} = tour(e(g)+1:e(g+1));
    end
end

function [tour,cuts] = flatten_routes(routes)
    L = cellfun(@numel,routes);
    tour = cell2mat(routes);
    cuts = cumsum(L(1:end-1));
end

function c = ox(a,b)
    n = numel(a);
    i = randi(n); j = randi(n);
    if i > j, t = i; i = j; j = t; end
    c = zeros(1,n);
    c(i:j) = a(i:j);
    mask = true(1,n); mask(i:j) = false;
    c(mask) = b(~ismember(b,a(i:j)));
end

function c = mut_swap(c)
    n = numel(c);
    i = randi(n); j = randi(n);
    c([i j]) = c([j i]);
end

function c = mut_relocate(c)
    n = numel(c);
    i = randi(n);
    v = c(i); c(i) = [];
    j = randi(numel(c)+1);
    c = [c(1:j-1), v, c(j:end)];
end

function cuts = mut_cuts(cuts,n)
    if isempty(cuts), return; end
    k = randi(numel(cuts));
    cuts(k) = min(n-1,max(1,cuts(k) + randi([-1 1])));
    cuts = unique(cuts(cuts > 0 & cuts < n));
end

function [dist,load,late] = route_eval(Problem,seg)
    if isempty(seg), dist = 0; load = 0; late = 0; return; end
    m = Problem.n + 1;
    DMv = Problem.DM(:);
    p = [1,seg+1,1];
    dist = sum(DMv(p(1:end-1) + (p(2:end)-1)*m));
    load = sum(Problem.demand(seg+1));
    t = Problem.ready(1); prev = 1;
    late = 0;
    svc = Problem.service; rdy = Problem.ready; du = Problem.due;
    for k = seg
        t = max(t + DMv(prev + k*m), rdy(k+1));
        if t > du(k+1), late = late + (t - du(k+1)); end
        t = t + svc(k+1);
        prev = k + 1;
    end
    t = t + DMv(prev);
    if t > du(1), late = late + (t - du(1)); end
end

function cv = route_cv(Problem,seg)
    [~,load,late] = route_eval(Problem,seg);
    cv = max(0,load-Problem.Q)/Problem.Q + late/Problem.horizon;
end

function routes = ls_2opt(Problem,routes)
    m = Problem.n + 1;
    DMv = Problem.DM(:);
    for r = 1:numel(routes)
        seg = routes{r};
        L = numel(seg);
        if L < 3 || L > 40, continue; end
        q = [1,seg+1,1];
        for sweep = 1:2
            moved = false;
            for i = 1:L-1
                for j = i+1:L
                    delta = DMv(q(i)+ (q(j+1)-1)*m) + DMv(q(i+1)+ (q(j+2)-1)*m) ...
                          - DMv(q(i)+ (q(i+1)-1)*m) - DMv(q(j+1)+ (q(j+2)-1)*m);
                    if delta < -1e-9
                        newseg = seg; newseg(i:j) = seg(j:-1:i);
                        [~,~,l0] = route_eval(Problem,seg);
                        [~,~,l1] = route_eval(Problem,newseg);
                        if l1 <= l0 + 1e-9
                            seg = newseg; q = [1,seg+1,1]; moved = true;
                        end
                    end
                end
            end
            if ~moved, break; end
        end
        routes{r} = seg;
    end
end

function routes = ls_relocate(Problem,routes,ncand,nnear)
    R = numel(routes);
    if R < 2, return; end
    for r = 1:R
        if numel(routes{r}) > 50, return; end
    end
    for it = 1:ncand
        rs = randperm(R);
        done = false;
        for a = rs
            segA = routes{a};
            if isempty(segA), continue; end
            ci = randi(numel(segA));
            c = segA(ci);
            rest = [segA(1:ci-1), segA(ci+1:end)];
            dA0 = route_eval(Problem,segA);
            dA1 = route_eval(Problem,rest);
            others = rs(rs~=a);
            if isempty(others), continue; end
            firsts = -ones(1,numel(others));
            for q = 1:numel(others)
                s = routes{others(q)};
                if ~isempty(s), firsts(q) = s(1); end
            end
            valid = find(firsts > 0);
            if isempty(valid), continue; end
            [~,order] = sort(Problem.DM(c+1,firsts(valid)+1));
            targets = others(valid(order(1:min(nnear,numel(valid)))));
            bestcv = inf; bestgain = 1e-9; bestb = 0; bestpos = 0;
            for b = targets
                segB = routes{b};
                dB0 = route_eval(Problem,segB);
                cvB0 = route_cv(Problem,segB);
                for pos = 1:numel(segB)+1
                    newB = [segB(1:pos-1), c, segB(pos:end)];
                    dB1 = route_eval(Problem,newB);
                    gain = (dA0 - dA1) + (dB0 - dB1);
                    dcv = route_cv(Problem,newB) - cvB0;
                    if dcv < bestcv - 1e-12 || (dcv <= bestcv + 1e-12 && gain > bestgain)
                        bestcv = dcv; bestgain = gain; bestb = b; bestpos = pos;
                    end
                end
            end
            if bestb > 0 && (bestcv < -1e-12 || (abs(bestcv) <= 1e-12 && bestgain > 1e-9))
                routes{bestb} = [routes{bestb}(1:bestpos-1), c, routes{bestb}(bestpos:end)];
                routes{a} = rest;
                done = true;
                break;
            end
        end
        if ~done, break; end
    end
end

function routes_out = ls_eliminate(Problem,routes)
    routes_out = routes;
    R = numel(routes);
    if R < 2, return; end
    for r = 1:R
        if route_cv(Problem,routes{r}) > 1e-12, return; end
    end
    loads = zeros(1,R);
    for r = 1:R, loads(r) = sum(Problem.demand(routes{r}+1)); end
    nonempty = find(cellfun(@numel,routes) > 0);
    if numel(nonempty) < 2, return; end
    [~,k] = min(loads(nonempty));
    victims = routes{nonempty(k)};
    work = routes;
    work(nonempty(k)) = [];
    emptyIdx = find(cellfun(@numel,work) == 0);
    work(emptyIdx) = [];
    remaining = victims;
    ok = true;
    while ~isempty(remaining)
        nb = numel(work);
        best  = inf(1,numel(remaining));
        best2 = inf(1,numel(remaining));
        bestloc = zeros(numel(remaining),2);
        for ci = 1:numel(remaining)
            c = remaining(ci);
            cvec = [];
            for b = 1:nb
                segB = work{b};
                cvB0 = route_cv(Problem,segB);
                dB0 = route_eval(Problem,segB);
                for pos = 1:numel(segB)+1
                    newB = [segB(1:pos-1), c, segB(pos:end)];
                    dcv = route_cv(Problem,newB) - cvB0;
                    if dcv <= 1e-12
                        dd = route_eval(Problem,newB) - dB0;
                        cvec(end+1,:) = [dd, b, pos]; %#ok<AGROW>
                    end
                end
            end
            if isempty(cvec)
                ok = false; break;
            end
            cvec = sortrows(cvec,1);
            best(ci) = cvec(1,1);
            bestloc(ci,:) = cvec(1,2:3);
            if size(cvec,1) > 1
                best2(ci) = cvec(2,1);
            else
                best2(ci) = cvec(1,1) + 1e6;
            end
        end
        if ~ok, break; end
        [~,pick] = max(best2 - best);
        c = remaining(pick);
        b = bestloc(pick,1); pos = bestloc(pick,2);
        work{b} = [work{b}(1:pos-1), c, work{b}(pos:end)];
        remaining(pick) = [];
    end
    if ok
        routes_out = work;
    end
end

function routes = ls_repair(Problem,routes,maxoff)
    if nargin < 3, maxoff = 8; end
    anybad = false;
    for r = 1:numel(routes)
        if route_cv(Problem,routes{r}) > 1e-12, anybad = true; break; end
    end
    if ~anybad, return; end
    offenders = [];
    for r = 1:numel(routes)
        seg = routes{r};
        while ~isempty(seg) && route_cv(Problem,seg) > 1e-12 ...
                && numel(offenders) < maxoff
            load = sum(Problem.demand(seg+1));
            if load > Problem.Q + 1e-9
                [~,k] = max(Problem.demand(seg+1));
            else
                [~,~,k] = late_worst(Problem,seg);
            end
            offenders(end+1) = seg(k); %#ok<AGROW>
            seg = [seg(1:k-1), seg(k+1:end)];
        end
        routes{r} = seg;
    end
    routes = routes(cellfun(@numel,routes) > 0);
    while ~isempty(offenders)
        best = inf(1,numel(offenders)); best2 = best;
        bestloc = zeros(numel(offenders),2);
        for ci = 1:numel(offenders)
            c = offenders(ci);
            cvec = [];
            for b = 1:numel(routes)+1
                if b <= numel(routes)
                    segB = routes{b};
                else
                    segB = [];
                end
                for pos = 1:numel(segB)+1
                    newB = [segB(1:pos-1), c, segB(pos:end)];
                    if route_cv(Problem,newB) <= 1e-12
                        cvec(end+1,:) = [route_eval(Problem,newB), b, pos]; %#ok<AGROW>
                    end
                end
            end
            if isempty(cvec)
                best(ci) = inf; best2(ci) = inf; bestloc(ci,:) = [0 0];
                continue;
            end
            cvec = sortrows(cvec,1);
            best(ci) = cvec(1,1);
            bestloc(ci,:) = cvec(1,2:3);
            if size(cvec,1) > 1, best2(ci) = cvec(2,1); else, best2(ci) = cvec(1,1)+1e6; end
        end
        if all(best == inf)
            for ci = 1:numel(offenders)
                if numel(routes) < Problem.Kmax
                    routes{end+1} = offenders(ci);
                else
                    [~,lb] = min(cellfun(@(s) sum(Problem.demand(s+1)), routes));
                    routes{lb} = [routes{lb}, offenders(ci)];
                end
            end
            return;
        end
        valid = best < inf;
        regret = best2 - best; regret(~valid) = -inf;
        [~,pick] = max(regret);
        c = offenders(pick);
        b = bestloc(pick,1); pos = bestloc(pick,2);
        if b > numel(routes)
            if numel(routes) < Problem.Kmax
                routes{end+1} = c;
            else
                [~,lb] = min(cellfun(@(s) sum(Problem.demand(s+1)), routes));
                routes{lb} = [routes{lb}, c];
            end
        else
            routes{b} = [routes{b}(1:pos-1), c, routes{b}(pos:end)];
        end
        offenders(pick) = [];
    end
end

function [late,ltot,kworst,tworst] = late_worst(Problem,seg)
    m = Problem.n + 1;
    DMv = Problem.DM(:);
    t = Problem.ready(1); prev = 1;
    late = zeros(1,numel(seg)); ltot = 0; kworst = 0; tworst = 0;
    for k = 1:numel(seg)
        c = seg(k);
        t = max(t + DMv(prev + c*m), Problem.ready(c+1));
        if t > Problem.due(c+1)
            late(k) = t - Problem.due(c+1);
            ltot = ltot + late(k);
            if late(k) > tworst, tworst = late(k); kworst = k; end
        end
        t = t + Problem.service(c+1);
        prev = c + 1;
    end
    if isempty(kworst) || kworst == 0, kworst = numel(seg); end
end
