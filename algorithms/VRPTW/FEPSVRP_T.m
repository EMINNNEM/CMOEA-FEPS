classdef FEPSVRP_T < ALGORITHM
% <2025> <multi/many> <real> <constrained> <real-world>
% FEPSVRP with binary tournament mating selection (GenOff_T) for fair
% comparison against CCMO_VRP, APSEA_VRP, and BiCo_VRP on MOVRPTW.
% Core FEPS mechanism (MP/EP/DP coevolution, elastic EP sizing, dual-signal
% stagnation gate) is 100% identical to FEPSVRP.

    methods
        function main(Algorithm,Problem)
            Ns = floor(Problem.N/3);
            Population = Problem.Initialization();
            a2 = 0.05;
            EP  = Population(1:ceil(Problem.N/2));
            DP  = [];
            MP  = Population;
            Offspring = Population;
            zmin      = min(Population.objs,[],1);
            maxGenEst = ceil(Problem.maxFE/Problem.N) + 50;
            ideal_points  = zeros(maxGenEst,Problem.M);
            nadir_points  = zeros(maxGenEst,Problem.M);
            ideal_points2 = zeros(maxGenEst,Problem.M);
            nadir_points2 = zeros(maxGenEst,Problem.M);

            VR  = 1;
            VR2 = 1;
            gen = 1;
            last_gen = 20;
            CR = 0;
            c  = 1;
            curSize = Problem.N;
            vec_size = [];

            while Algorithm.NotTerminated(MP)
                ideal_points(gen,:)  = min(MP.objs,[],1);
                nadir_points(gen,:)  = max(MP.objs,[],1);
                ideal_points2(gen,:) = min(EP.objs,[],1);
                nadir_points2(gen,:) = max(EP.objs,[],1);

                zmin = min(zmin, min(Offspring.objs, [], 1) - 1e-6);
                FR   = sum(sum(max(MP.cons,0),2)==0)/length(MP);

                sizePrev = curSize; logTerm = NaN; tempRaw = NaN; temp = NaN; stallFlag = NaN;
                if gen > last_gen
                    VR  = calc_maxchange(ideal_points,nadir_points,gen,last_gen);
                    VR2 = calc_maxchange(ideal_points2,nadir_points2,gen,last_gen);
                    logTerm = log2((1+CR)*(1+VR2)/(1+FR/2));
                    tempRaw = ceil(curSize*logTerm*c);
                    temp = tempRaw;
                    if temp < 5
                        temp = 5;
                    elseif temp > Problem.N
                        temp = Problem.N;
                    end
                    curSize = ceil(curSize*0.7+temp*0.3);
                    if VR2 < a2 && VR < a2
                        c = 1 - Problem.FE/Problem.maxFE;
                        stallFlag = 1;
                    else
                        c = c + 0.1;
                        stallFlag = 0;
                    end
                end

                MP = Feasibility(MP, Offspring, Problem.N);
                DP = Diversity(DP, Offspring, zmin, Ns);
                UPop_Off = Offspring(1:min(curSize,length(Offspring)));
                CR = sum(ismember(MP.objs,UPop_Off.objs,"rows")) / length(EP);
                EP = Forward(EP, Offspring, curSize);

                Offspring = GenOff_T(Problem,EP,DP,MP);
                gen = gen + 1;

                score = NaN;
                vec_size = cat(1,vec_size,[Problem.FE,gen,curSize,FR,VR2,CR,score, ...
                    VR, c, tempRaw, temp, sizePrev, logTerm, stallFlag]);
                if Problem.FE >= Problem.maxFE
                    Algorithm.metric.traj = vec_size;
                end
            end
        end
    end
end

function VR = calc_maxchange(ideal_points,nadir_points,gen,last_gen)
    delta_value = 1e-6 * ones(1,size(ideal_points,2));
    rz  = abs((ideal_points(gen,:) - ideal_points(gen - last_gen + 1,:)) ./ max(ideal_points(gen-last_gen+1,:),delta_value));
    nrz = abs((nadir_points(gen,:) - nadir_points(gen - last_gen + 1,:)) ./ max(nadir_points(gen-last_gen+1,:),delta_value));
    VR  = max([rz,nrz]);
end
