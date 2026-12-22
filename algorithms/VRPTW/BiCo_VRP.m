classdef BiCo_VRP < ALGORITHM
% <2022> <multi> <real> <constrained> <real-world>
% BiCo adapted to MOVRPTW using the exact same vrptw_op variation operator as FEPSVRP.
% Self-contained (local MatingSelection, UpdateArc, EnvironmentalSelection) to avoid path shadowing.

    methods
        function main(Algorithm,Problem)
            %% Generate initial population
            Population = Problem.Initialization();
            ArcPop     = [];

            %% Optimization
            while Algorithm.NotTerminated(Population)
                AllPop     = [Population,ArcPop];
                MatingPool = local_MatingSelection(Population,ArcPop,Problem.N);
                % Pair parents to generate Problem.N offspring via shared vrptw_op
                nP = length(MatingPool);
                idxA = randi(nP,1,Problem.N);
                idxB = randi(nP,1,Problem.N);
                Offspring  = vrptw_op(Problem,MatingPool(idxA),MatingPool(idxB));
                ArcPop     = local_UpdateArc([AllPop,Offspring],Problem.N);
                Population = local_EnvSel([Population,Offspring],Problem.N);
            end
        end
    end
end

function MatingPool = local_MatingSelection(Population,ArcPop,N)
    MatingPool = [];
    if length(ArcPop) < N
        SelectedIndex = TournamentSelection(2,N,-sum(max(0,Population.cons),2));
        MatingPool    = Population(SelectedIndex);
    else
        AllPop = [Population,ArcPop];
        Zmin   = min(AllPop.objs,[],1);
        PopObj = (AllPop.objs-repmat(Zmin,size(AllPop.objs,1),1))./(repmat(max(AllPop.objs,[],1),size(AllPop.objs,1),1)-repmat(Zmin,size(AllPop.objs,1),1)+1e-10)+1e-10;
        Cosine = 1 - pdist2(PopObj,PopObj,'cosine');
        Cosine = Cosine.*(1-eye(size(PopObj,1)));
        Temp     = sort(-Cosine,2);
        [~,Rank] = sortrows(Temp);
        CV1 = sum(max(0,Population.cons),2);
        CV2 = sum(max(0,ArcPop.cons),2);
        Angle1 = Rank(1:N);
        Angle2 = Rank(N+1:length(AllPop));
        Index1 = randi(N,1,N);
        Index2 = randi(length(ArcPop),1,N);
        i = 0;
        while length(MatingPool) < N && i+2 <= N
            if CV1(Index1(i+1)) < CV2(Index2(i+1))
                MatingPool = [MatingPool,Population(Index1(i+1))]; %#ok<AGROW>
            else
                MatingPool = [MatingPool,ArcPop(Index2(i+1))]; %#ok<AGROW>
            end
            if Angle1(Index1(i+2)) < Angle2(Index2(i+2))
                MatingPool = [MatingPool,Population(Index1(i+2))]; %#ok<AGROW>
            else
                MatingPool = [MatingPool,ArcPop(Index2(i+2))]; %#ok<AGROW>
            end
            i = i + 2;
        end
        if length(MatingPool) > N
            MatingPool = MatingPool(1:N);
        end
    end
end

function ArcPop = local_UpdateArc(Population,N)
    [FrontNo,~] = NDSort([Population.objs,sum(max(0,Population.cons),2)],1);
    Population  = Population(FrontNo==1);
    Population  = Population(sum(max(0,Population.cons),2)>0);
    if length(Population) < N
        ArcPop = Population;
    else
        Zmax = max(Population.objs,[],1);
        Next = true(1,length(Population));
        Delete = local_LastSelection(Population(Next).objs,-sum(max(0,Population.cons),2),sum(Next)-N,Zmax);
        Temp = find(Next);
        Next(Temp(Delete)) = false;
        ArcPop = Population(Next);
    end
end

function Delete = local_LastSelection(PopObj,PopCons,K,Zmax)
    N = size(PopObj,1);
    PopObj = (PopObj-repmat(Zmax,N,1))./(repmat(min(PopObj,[],1),N,1)-repmat(Zmax,N,1)-1e-10);
    Cosine = 1 - pdist2(PopObj,PopObj,'cosine');
    Cosine(isnan(Cosine)) = -inf;
    Cosine(logical(eye(N))) = -inf;
    Delete = false(1,N);
    while sum(Delete) < K
        maxVal = max(Cosine(:));
        if ~isfinite(maxVal)
            Remain = find(~Delete);
            pick = Remain(randi(numel(Remain)));
            Delete(pick) = true;
            Cosine(:,pick) = -inf;
            Cosine(pick,:) = -inf;
            continue;
        end
        [Jmin_row,Jmin_column] = find(Cosine==maxVal);
        j = randi(length(Jmin_row));
        Temp_1 = Jmin_row(j);
        Temp_2 = Jmin_column(j);
        if (PopCons(Temp_1) < PopCons(Temp_2)) || (PopCons(Temp_1) == PopCons(Temp_2) && rand < 0.5)
            Delete(Temp_1) = true;
            Cosine(:,Temp_1) = -inf;
            Cosine(Temp_1,:) = -inf;
        else
            Delete(Temp_2) = true;
            Cosine(:,Temp_2) = -inf;
            Cosine(Temp_2,:) = -inf;
        end
    end
end

function Population = local_EnvSel(Population,N)
    [FrontNo,MaxFNo] = NDSort(Population.objs,Population.cons,N);
    Next = FrontNo < MaxFNo;
    Last = find(FrontNo==MaxFNo);
    if sum(Next)+length(Last)-N == 0
        Next(Last) = true;
    else
        Del = local_Truncation(Population,Last,sum(Next)+length(Last)-N);
        Next(Last(~Del)) = true;
    end
    Population = Population(Next);
end

function Del = local_Truncation(Population,Last,K)
    Zmin   = min(Population.objs,[],1);
    PopObj = (Population.objs-repmat(Zmin,size(Population.objs,1),1))./(repmat(max(Population.objs,[],1),size(Population.objs,1),1)-repmat(Zmin,size(Population.objs,1),1)+1e-10)+1e-10;
    PopObj = PopObj(Last,:);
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
