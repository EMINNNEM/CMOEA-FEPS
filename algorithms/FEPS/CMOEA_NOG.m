classdef CMOEA_NOG < ALGORITHM
% <2025> <multi/many> <real/binary/permutation><constrained/none>
% Ablation variant A2 of FEPS (CMOEA): the elastic size rule (eqs. (6)(7))
% is kept, but the activity incentive factor is DISABLED (gamma == 1, never
% accumulated and never reset). Everything else is identical to CMOEA.m.
%   temp = ceil(size * logTerm),  logTerm = log2((1+CR)(1+VR')/(1+FR/2))
%   size = ceil(0.7*size + 0.3*temp), temp clamped to [5, N]
% Used for the mechanism-isolation (ablation) experiment of the paper.

    methods
        function main(Algorithm,Problem)
            %% Parameter setting
            Ns = floor(Problem.N/3);
            %% Generate random population
            Population = Problem.Initialization();
            a2 = 0.05;
            EP  = Population(1:ceil(Problem.N/2));
            DP  = [];
            MP = Population;
            Offspring = Population;
            zmin      = min(Population.objs,[],1);
            ideal_points = zeros(ceil(Problem.maxFE/Problem.N),Problem.M);
            nadir_points = zeros(ceil(Problem.maxFE/Problem.N),Problem.M);

            ideal_points2 = zeros(ceil(Problem.maxFE/Problem.N),Problem.M);
            nadir_points2 = zeros(ceil(Problem.maxFE/Problem.N),Problem.M);

            VR = 1;
            VR2 = 1;

            gen = 1;
            last_gen = 20;
            FR = sum(sum(max(MP.cons,0),2)==0)/length(MP);
            CR = 0;
            c = 1;                      % [ABLATION A2] constant incentive factor
            size = Problem.N;

            %% Optimization
            while Algorithm.NotTerminated(MP)

                ideal_points(gen,:) = min(MP.objs,[],1);
                nadir_points(gen,:) = max(MP.objs,[],1);

                ideal_points2(gen,:) = min(EP.objs,[],1);
                nadir_points2(gen,:) = max(EP.objs,[],1);

                zmin = min(zmin, min(Offspring.objs, [], 1) - 1e-6);

                FR = sum(sum(max(MP.cons,0),2)==0)/length(MP);
                if gen > last_gen
                    VR = calc_maxchange(ideal_points,nadir_points,gen,last_gen);
                    VR2 = calc_maxchange(ideal_points2,nadir_points2,gen,last_gen);

                    logTerm = log2((1+CR)*(1+VR2)/(1+FR/2));
                    temp = ceil(size*logTerm*c);       % c == 1 (fixed)
                    if temp < 5
                        temp = 5;
                    elseif temp > Problem.N
                        temp = Problem.N;
                    end
                    size = ceil(size*0.7+temp*0.3);
                    % [ABLATION A2] no gamma update (neither accumulation
                    % nor stagnation-triggered reset)
                end

                MP  = Feasibility(MP, Offspring, Problem.N);
                DP   = Diversity(DP, Offspring, zmin, Ns);
                UPop_Off = Offspring(1:size);
                CR = sum(ismember(MP.objs,UPop_Off.objs,"rows")) / length(EP);
                EP   = Forward(EP, Offspring ,size);

                Offspring = GenOff(Problem,EP,DP,MP);
                gen = gen+1;
            end
        end
    end
end

function VR = calc_maxchange(ideal_points,nadir_points,gen,last_gen)
    delta_value = 1e-6 * ones(1,size(ideal_points,2));
    rz = abs((ideal_points(gen,:) - ideal_points(gen - last_gen + 1,:)) ./ max(ideal_points(gen-last_gen+1,:),delta_value));
    nrz = abs((nadir_points(gen,:) - nadir_points(gen - last_gen + 1,:)) ./ max(nadir_points(gen - last_gen + 1,:),delta_value));
    VR = max([rz,nrz]);
end
