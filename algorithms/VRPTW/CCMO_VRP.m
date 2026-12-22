classdef CCMO_VRP < ALGORITHM
% <2021> <multi> <real> <constrained> <real-world>
% CCMO adapted to MOVRPTW using the exact same vrptw_op variation operator as FEPSVRP.
% Self-contained (local CalFitness & EnvironmentalSelection) to avoid MATLAB path shadowing.

    methods
        function main(Algorithm,Problem)
            %% Generate initial populations
            Population1 = Problem.Initialization();
            Population2 = Problem.Initialization();
            Fitness1    = local_CalFitness(Population1.objs,Population1.cons);
            Fitness2    = local_CalFitness(Population2.objs);

            half1 = floor(Problem.N/2);
            half2 = Problem.N - half1;

            %% Optimization
            while Algorithm.NotTerminated(Population1)
                MatingPool1 = TournamentSelection(2,2*half1,Fitness1);
                MatingPool2 = TournamentSelection(2,2*half2,Fitness2);
                Offspring1  = vrptw_op(Problem,Population1(MatingPool1(1:half1)),Population1(MatingPool1(half1+1:2*half1)));
                Offspring2  = vrptw_op(Problem,Population2(MatingPool2(1:half2)),Population2(MatingPool2(half2+1:2*half2)));
                [Population1,Fitness1] = local_EnvSel([Population1,Offspring1,Offspring2],Problem.N,true);
                [Population2,Fitness2] = local_EnvSel([Population2,Offspring1,Offspring2],Problem.N,false);
            end
        end
    end
end

function [Population,Fitness] = local_EnvSel(Population,N,isOrigin)
    if isOrigin
        Fitness = local_CalFitness(Population.objs,Population.cons);
    else
        Fitness = local_CalFitness(Population.objs);
    end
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
    [Fitness,rank] = sort(Fitness);
    Population = Population(rank);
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
    D = 1./(Distance(:,floor(sqrt(N)))+2);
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
