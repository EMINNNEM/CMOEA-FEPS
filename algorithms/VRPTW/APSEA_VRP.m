classdef APSEA_VRP < ALGORITHM
% <2025> <multi> <real> <constrained> <real-world>
% Official PlatEMO v4.17 APSEA (Tian et al., Neurocomputing 2025) adapted
% to MOVRPTW using the exact same vrptw_op variation operator as FEPSVRP.
% Self-contained (local CalFitness and EnvironmentalSelection_* functions)
% to avoid MATLAB path shadowing.
% alpha --- 0.05 --- Minimum ratio of feasible solution in Population1
% beta  --- 0.05 --- Minimum change rate of objectives in Population1
% cp    ---    5 --- Decrease trend of the dynamic constraint boundary

    methods
        function main(Algorithm,Problem)
            [alpha,beta,cp] = Algorithm.ParameterSet(0.05,0.05,5);
            Population1  = Problem.Initialization();
            Population2  = Problem.Initialization();
            Fitness1     = local_CalFitness(Population1.objs,Population1.cons);
            Fitness2     = local_CalFitness(Population2.objs);
            last_gen     = 20;
            maxGenEst    = ceil(Problem.maxFE/Problem.N) + 50;
            ideal_points = zeros(maxGenEst,Problem.M);
            nadir_points = zeros(maxGenEst,Problem.M);
            epsilon0     = max(sum(max(0,Population2.cons),2));
            if epsilon0 == 0
                epsilon0 = 1;
            end
            gen  = 1;
            traj = [];

            %% Optimization
            while Algorithm.NotTerminated(Population1)
                FR = sum(sum(max(Population1.cons,0),2)==0)/length(Population1);
                ideal_points(gen,:) = min(Population1.objs,[],1);
                nadir_points(gen,:) = max(Population1.objs,[],1);
                max_change = 1;
                if gen > last_gen
                    max_change = local_calc_maxchange(ideal_points,nadir_points,gen,last_gen);
                end

                if FR <= alpha || gen <= last_gen
                    N = max(ceil(Problem.N/2*(1-log2(1+FR))+Problem.N/2*(1-log2(1+Problem.FE/Problem.maxFE))),2);
                    MatingPool1 = TournamentSelection(2,2*Problem.N,Fitness1);
                    MatingPool2 = TournamentSelection(2,2*N,Fitness2);
                    Offspring1  = vrptw_op(Problem,Population1(MatingPool1(1:Problem.N)),Population1(MatingPool1(Problem.N+1:2*Problem.N)));
                    Offspring2  = vrptw_op(Problem,Population2(MatingPool2(1:N)),Population2(MatingPool2(N+1:2*N)));
                    [Population1, Fitness1] = local_EnvSel_CDP([Population1,Offspring1,Offspring2],Problem.N);
                    [Population2, Fitness2] = local_EnvSel_noCon([Population2,Offspring1,Offspring2],N);
                    curN2 = N;
                elseif max_change > beta
                    epsilon = local_ReduceBoundary(epsilon0,gen,ceil(Problem.maxFE/Problem.N)-1,cp);
                    N = max(ceil(Problem.N/2*(1-log2(1+FR))+Problem.N/2*(1-log2(1+Problem.FE/Problem.maxFE))),2);
                    MatingPool1 = TournamentSelection(2,2*Problem.N,Fitness1);
                    MatingPool2 = TournamentSelection(2,2*N,Fitness2);
                    Offspring1  = vrptw_op(Problem,Population1(MatingPool1(1:Problem.N)),Population1(MatingPool1(Problem.N+1:2*Problem.N)));
                    Offspring2  = vrptw_op(Problem,Population2(MatingPool2(1:N)),Population2(MatingPool2(N+1:2*N)));
                    [Population1, Fitness1] = local_EnvSel_CDP([Population1,Offspring1,Offspring2],Problem.N);
                    [Population2, Fitness2] = local_EnvSel_Eps([Population2,Offspring1,Offspring2],N,epsilon);
                    curN2 = N;
                else
                    MatingPool1 = TournamentSelection(2,2*Problem.N,Fitness1);
                    Offspring1  = vrptw_op(Problem,Population1(MatingPool1(1:Problem.N)),Population1(MatingPool1(Problem.N+1:2*Problem.N)));
                    [Population1, Fitness1] = local_EnvSel_CDP([Population1,Offspring1],Problem.N);
                    curN2 = 0;
                end

                traj = cat(1,traj,[Problem.FE, gen, curN2, FR, max_change]);
                gen  = gen + 1;
                if Problem.FE >= Problem.maxFE
                    Algorithm.metric.traj = traj;
                end
            end
        end
    end
end

function max_change = local_calc_maxchange(ideal_points,nadir_points,gen,last_gen)
    delta_value = 1e-6 * ones(1,size(ideal_points,2));
    rz  = abs((ideal_points(gen,:) - ideal_points(gen - last_gen + 1,:)) ./ max(ideal_points(gen - last_gen + 1,:),delta_value));
    nrz = abs((nadir_points(gen,:) - nadir_points(gen - last_gen + 1,:)) ./ max(nadir_points(gen - last_gen + 1,:),delta_value));
    max_change = max([rz, nrz]);
end

function epsn = local_ReduceBoundary(eF, k, MaxK, cp)
    z        = 1e-8;
    Nearzero = 1e-15;
    B        = MaxK./power(log((eF + z)./z), 1.0./cp);
    B(B==0)  = B(B==0) + Nearzero;
    f        = eF.* exp( -(k./B).^cp );
    tmp      = find(abs(f-z) < Nearzero);
    f(tmp)   = f(tmp).*0 + z;
    epsn     = f - z;
    epsn(epsn<=0) = 0;
end

function [Population,Fitness] = local_EnvSel_CDP(Population,N)
    Fitness = local_CalFitness(Population.objs,Population.cons);
    Next = Fitness < 1;
    if sum(Next) < N
        [~,Rank] = sort(Fitness);
        Next(Rank(1:N)) = true;
    elseif sum(Next) > N
        Del  = local_Truncation(Population(Next).objs,sum(Next)-N);
        Temp = find(Next);
        Next(Temp(Del)) = false;
    end
    Population = Population(Next);
    Fitness    = Fitness(Next);
end

function [Population,Fitness] = local_EnvSel_noCon(Population,N)
    Fitness = local_CalFitness(Population.objs);
    Next = Fitness < 1;
    if sum(Next) < N
        [~,Rank] = sort(Fitness);
        Next(Rank(1:N)) = true;
    elseif sum(Next) > N
        Del  = local_Truncation(Population(Next).objs,sum(Next)-N);
        Temp = find(Next);
        Next(Temp(Del)) = false;
    end
    Population = Population(Next);
    Fitness    = Fitness(Next);
end

function [return_pop,return_Fitness] = local_EnvSel_Eps(Population,N,VAR)
    fPopulation  = Population(sum(max(0,Population.cons),2)<=VAR);
    ifPopulation = Population(sum(max(0,Population.cons),2)>VAR);

    if isempty(fPopulation)
        ifFitness = local_CalFitness(ifPopulation.objs,ifPopulation.cons);
        Next2 = ifFitness < 1;
        if sum(Next2) <= N
            [~,Rank] = sort(ifFitness);
            Next2(Rank(1:N)) = true;
        elseif sum(Next2) > N
            Del  = local_Truncation(ifPopulation(Next2).objs, sum(Next2)-N);
            Temp = find(Next2);
            Next2(Temp(Del)) = false;
        end
        ifPopulation = ifPopulation(Next2);
        ifFitness    = ifFitness(Next2);
        [ifFitness,rank] = sort(ifFitness);
        ifPopulation     = ifPopulation(rank);
        fPopulation = [];
        fFitness    = [];
    elseif length(fPopulation) <= N
        fFitness = local_CalFitness([fPopulation.objs, sum(max(0,fPopulation.cons),2)]);
        Next     = fFitness < 1;
        [~,Rank] = sort(fFitness);
        Next(Rank(1:length(fPopulation))) = true;
        fPopulation = fPopulation(Next);
        fFitness    = fFitness(Next);
        [fFitness,rank] = sort(fFitness);
        fPopulation     = fPopulation(rank);

        ifFitness = local_CalFitness(ifPopulation.objs,ifPopulation.cons);
        Next2     = ifFitness < 1;
        if sum(Next2) <= N - length(fPopulation)
            [~,Rank] = sort(ifFitness);
            Next2(Rank(1:N - length(fPopulation))) = true;
        elseif sum(Next2) > N - length(fPopulation)
            Del  = local_Truncation(ifPopulation(Next2).objs, sum(Next2)-(N - length(fPopulation)));
            Temp = find(Next2);
            Next2(Temp(Del)) = false;
        end
        ifPopulation = ifPopulation(Next2);
        ifFitness    = ifFitness(Next2) + max(fFitness);
        [ifFitness,rank] = sort(ifFitness);
        ifPopulation     = ifPopulation(rank);
    else
        fFitness = local_CalFitness([fPopulation.objs,sum(max(0,fPopulation.cons),2)]);
        Next = fFitness < 1;
        if sum(Next) <= N
            [~,Rank] = sort(fFitness);
            Next(Rank(1:N)) = true;
        elseif sum(Next) > N
            Del  = local_Truncation(fPopulation(Next).objs, sum(Next)-N);
            Temp = find(Next);
            Next(Temp(Del)) = false;
        end
        fPopulation = fPopulation(Next);
        fFitness    = fFitness(Next);
        [fFitness,rank] = sort(fFitness);
        fPopulation     = fPopulation(rank);
        ifPopulation = [];
        ifFitness    = [];
    end

    return_pop     = [fPopulation,ifPopulation];
    return_Fitness = [fFitness,ifFitness];
end

function Fitness = local_CalFitness(PopObj,PopCon)
    N = size(PopObj,1);
    if nargin == 1
        CV = zeros(N,1);
    else
        CV = sum(max(0,PopCon),2);
    end
    Dominate = false(N);
    for i = 1:N-1
        for j = i+1:N
            if CV(i) < CV(j)
                Dominate(i,j) = true;
            elseif CV(i) > CV(j)
                Dominate(j,i) = true;
            else
                k = any(PopObj(i,:)<PopObj(j,:)) - any(PopObj(i,:)>PopObj(j,:));
                if k == 1
                    Dominate(i,j) = true;
                elseif k == -1
                    Dominate(j,i) = true;
                end
            end
        end
    end
    S = sum(Dominate,2);
    R = zeros(1,N);
    for i = 1:N
        R(i) = sum(S(Dominate(:,i)));
    end
    Distance = pdist2(PopObj,PopObj);
    Distance(logical(eye(length(Distance)))) = inf;
    Distance = sort(Distance,2);
    kIdx = max(1, min(N, floor(sqrt(N))));
    D = 1./(Distance(:,kIdx)+2);
    Fitness = R + D';
end

function Del = local_Truncation(PopObj,K)
    Distance = pdist2(PopObj,PopObj);
    Distance(logical(eye(length(Distance)))) = inf;
    Del = false(1,size(PopObj,1));
    while sum(Del) < K
        Remain   = find(~Del);
        Temp     = sort(Distance(Remain,Remain),2);
        [~,Rank] = sortrows(Temp);
        Del(Remain(Rank(1))) = true;
    end
end
